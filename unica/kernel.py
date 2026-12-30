"""Taylor series of the propagator of dY/dt = A(t) Y at one centre, in packed fixed-point arithmetic.

This is the inner loop of unica.transport.  It computes, for a centre c and a complex step h,

    S(v) = sum_k S_k v^k,    S(0) = 1,    d/dt S = A(t) S,    t = c + h v,

and returns S(1), S(-1) and, on request, weighted sums sum_k w_k S_k (used for integrals of S
over the step).  Three things make it fast compared with the plain recurrence for P(t)/q(t):

1. Partial fractions.  A(t) = sum_s sum_m A_{s,m} / (t - s)^m + sum_j A_j t^j is stored as
   sparse constant matrices.  Dividing a series by (t - s) is a two-term recurrence, so one
   Taylor order costs one product (sparse matrix) x S_k and a few scalar multiplications per
   row, whatever the degree of the common denominator.  A residue matrix of rank one at a
   simple pole is stored as column times row.
2. Fixed point.  Numbers are integers in units 2^(e_i + f_j - p).  The row and column
   exponents e_i, f_j come from a double-precision run of the first orders, and p is the
   working precision plus the guard bits this run asks for.  No ball arithmetic is involved.
3. Packing.  The entries of a row (real and imaginary parts separately) are the digits of a few
   long integers, so that scalar x row is a handful of integer multiplications.  All digits are
   rounded together with a shift and a mask.

The result is not rigorous.  Safeguards: the truncation is decided on the computed terms, entry
by entry; the sums are compared with the double-precision run, which detects an overflow of a
digit; and `Series.err` gives an estimate of the local error (truncation and rounding).
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from types import SimpleNamespace

import flint
import numpy as np
from flint import acb, acb_mat, arb, fmpq, fmpq_poly, fmpz, fmpz_mat
from scipy.sparse import csr_matrix

from . import compiled
from .linalg import extra_precision
from .speed import options

__all__ = ["PoleData", "Series", "SeriesKernel", "KernelError", "is_apparent", "partial_fractions"]

GUARD = 16                      # guard bits on top of those derived from the scales
MAX_SPREAD = 96                 # entries below 2^-MAX_SPREAD of their row/column unit lose accuracy
GROUP = 13                      # columns per packed integer
CLUSTER = 1e-2                  # poles closer than this (relative to the distance to the other poles) share one chain
SPARSE_DENSITY = 0.12           # below this share of non-zero coefficients the products are done entry by entry;
SPARSE_LIMBS = 2500             # for long numbers the limit rises to m/(m + SPARSE_LIMBS), m = limb products per entry
MAX_DATA_BITS = 4               # the coefficients are recomputed with more bits for a step that needs them, up to
                                # this multiple of the first choice
MEASURE_BITS = 64               # accuracy of the run that measures the sizes of the terms if the double run is lost
DOUBLE_LIMIT = 500              # the double run is lost if a term exceeds 2^DOUBLE_LIMIT
DOUBLE_NOISE = 1e-5             # or if its relative error is larger than this: it cannot check the sizes then
TAPER = 0                       # off; 8 reduces the bits to those the current order needs, at most 8 times
TAPER_MARGIN = 10               # bits kept above that need


class KernelError(RuntimeError):
    pass


class _MoreBits(Exception):
    """The step needs coefficients with this many bits."""


# ------------------------------------------------------------------------- partial fractions
@dataclass
class PoleData:
    s: acb                       # position (high precision)
    sd: complex
    real: bool
    apparent: bool               # all solutions are analytic there (exact test)
    levels: list                 # levels[m-1] = {(i, l): acb}, coefficient of (t - s)^(-m)
    skeleton: tuple | None       # (column {i: acb}, row {l: acb}) if the pole is simple, of rank one


def _entries(de) -> dict:
    n = de.n
    out = {}
    for i in range(n):
        for j in range(n):
            c = [P[i][j] for P in de.P]
            if any(x != 0 for x in c):
                out[(i, j)] = fmpq_poly(c)
    return out


def _simple_residue(ent: dict, q: fmpq_poly, f: fmpq_poly):
    """Residue matrix at the roots of the simple factor f, entries in Q[x]/f, and 1/q' mod f."""
    g, u, _ = q.derivative().xgcd(f)
    inv = (u / g[0]) % f
    R = {k: (p % f) * inv % f for k, p in ent.items()}
    return {k: v for k, v in R.items() if v != 0}, inv


def _mul_mod(A: dict, B: dict, f) -> dict:
    byrow = {}
    for (l, j), v in B.items():
        byrow.setdefault(l, []).append((j, v))
    out = {}
    for (i, l), a in A.items():
        for j, b in byrow.get(l, ()):
            out[(i, j)] = out.get((i, j), 0) + a * b
    out = {k: v % f for k, v in out.items()}
    return {k: v for k, v in out.items() if v != 0}


def is_apparent(ent: dict, q: fmpq_poly, f: fmpq_poly, R=None, inv=None) -> bool:
    """Exact sufficient test that every solution is analytic at the roots of the simple factor
    f of q.  With A = R/u + A_0 + O(u), u = t - s:  R^2 = R (exponents 0 and 1) and
    R A_0 (1 - R) = 0 (the equation (1 - R) y_1 = A_0 y_0 is solvable for every y_0 in the kernel
    of R).  Then there are n independent power-series solutions, hence no logarithm."""
    if R is None:
        R, inv = _simple_residue(ent, q, f)
    if _mul_mod(R, R, f) != R:
        return False
    # q = u g(u), A = p/(u g):  A_0 = (p' - p g'/g) / g,  g(0) = q'(s), g'(0) = q''(s)/2
    gg = q.derivative().derivative() / 2 * inv % f
    rows = {l for (_, l) in R}                     # only these rows of A_0 enter R A_0
    A0 = {}
    for (i, j), p in ent.items():
        if i in rows:
            v = (p.derivative() - p * gg) % f * inv % f
            if v != 0:
                A0[(i, j)] = v
    X = _mul_mod(R, A0, f)
    return X == _mul_mod(X, R, f)


def _rank_one(R: dict, f):
    """A pivot (i0, j0) if the matrix R over Q[x]/f has rank one, else None."""
    if not R:
        return None
    (i0, j0), pv = next(iter(R.items()))
    col = {i: v for (i, j), v in R.items() if j == j0}
    row = {j: v for (i, j), v in R.items() if i == i0}
    if len(col) * len(row) != len(R):
        return None
    for (i, j), v in R.items():
        if i not in col or j not in row or (v * pv - col[i] * row[j]) % f != 0:
            return None
    return i0, j0


def _poly_at(p: fmpq_poly, s: acb) -> acb:
    r = acb(0)
    for c in reversed(p.coeffs()):
        r = r * s + acb(c)
    return r


def _taylor(p: fmpq_poly, s, m: int) -> list:
    """First m Taylor coefficients of p at s (s an fmpq or an acb)."""
    exact = isinstance(s, fmpq)
    c = list(p.coeffs()) if exact else [acb(x) for x in p.coeffs()]
    d = len(c)
    for i in range(min(m, d)):
        for k in range(d - 2, i - 1, -1):
            c[k] = c[k] + s * c[k + 1]
    zero = fmpq(0) if exact else acb(0)
    return (c + [zero] * m)[:m]


MORE_BITS = 0, 640, 1920, 5760  # added to the working precision until every coefficient is accurate enough


class _Inaccurate(Exception):
    """A coefficient of the partial fractions lost too many bits to cancellation."""


def _accurate(v: acb, bits: int, size: float = 0.0) -> acb:
    """The midpoint of v, if v is known to `bits` bits: relative to itself or, if v may vanish, to the
    terms that cancel in it (of size at most `size`)."""
    if not v.is_finite():
        raise _Inaccurate
    if v.rel_accuracy_bits() < bits and not (v == 0) and not (
            size and v.contains(0) and abs(v).abs_upper() < arb(size) * arb(2) ** (-bits)):
        raise _Inaccurate
    return v.mid()


def partial_fractions(de, bits: int, need: int = 64):
    """Poles (list of PoleData) and polynomial part [{(i, l): acb}, ...] of A = P/q, computed with at least
    `bits` bits.  Rational poles are treated exactly.  Error bounds are followed, including those of the
    poles; the computation is repeated with more bits until every coefficient is known to `need` bits."""
    for more in MORE_BITS:
        try:
            return _partial_fractions(de, bits + more, need)
        except (_Inaccurate, ZeroDivisionError):
            continue
    raise KernelError("the partial fractions of the differential equation cannot be computed accurately enough")


@dataclass
class _Factor:
    """The exact part of the partial fractions at the roots of one irreducible factor f of q."""
    f: fmpq_poly
    e: int                       # its power in q
    residue: dict | None         # e = 1: the residue matrix, entries in Q[x]/f
    apparent: bool = False
    pivot: tuple | None = None   # if the residue matrix has rank one
    q: fmpq_poly | None = None   # e > 1: q mod f^(2 e)
    ent: dict | None = None      # e > 1: (i, l) -> (order of the pole, P_il mod f^e)


def _exact_fractions(de) -> tuple:
    """([_Factor], [{(i, l): coefficient}, ...] of the polynomial part), kept with the equation: every precision and
    the adjoint equation use the same exact data.  Taylor coefficients at a root of f up to the order e - 1 need P only
    modulo f^e, which has a much lower degree than P if q has many factors."""
    if "_fractions" in de.__dict__:
        return de.__dict__["_fractions"]
    ent, q, factors, poly = _entries(de), de.q, [], []
    for f, e in q.factor()[1]:
        if e == 1:
            R, inv = _simple_residue(ent, q, f)
            factors.append(_Factor(f, e, R, is_apparent(ent, q, f, R, inv), _rank_one(R, f)))
            continue
        low, fe = {}, f ** e
        for key, p in ent.items():
            p = r = p % fe
            if p == 0:
                continue                                  # f^e divides P: no pole
            mult = e
            while r % f == 0:
                r, mult = r // f, mult - 1
            low[key] = mult, p
        factors.append(_Factor(f, e, None, q=q % (fe * fe), ent=low))
    for key, p in ent.items():
        for j, c in enumerate((p // q).coeffs()) if p.degree() >= q.degree() else ():
            while len(poly) <= j:
                poly.append({})
            if c != 0:
                poly[j][key] = c
    de.__dict__["_fractions"] = factors, poly
    return factors, poly


def _partial_fractions(de, bits: int, need: int):
    factors, exact_poly = _exact_fractions(de)
    old = flint.ctx.prec
    flint.ctx.prec = bits
    try:
        poles = []
        for F in factors:
            f, e = F.f, F.e
            if f.degree() == 1:
                roots = [-f[0] / f[1]]
            else:
                roots = [z[0] if isinstance(z, tuple) else z for z in f.complex_roots()]
            for s in roots:
                exact = isinstance(s, fmpq)
                sa = acb(s).mid() if exact else s.mid()
                real = exact or bool(sa.imag == 0)
                if real:
                    sa = acb(sa.real)
                skel = None
                if F.residue is not None:
                    at = acb(s)                           # with its error bound
                    lev = [{k: _accurate(_poly_at(v, at), need) for k, v in F.residue.items()}]
                    if F.pivot:
                        i0, j0 = F.pivot
                        pv = lev[0][F.pivot]
                        skel = ({i: (v / pv).mid() for (i, j), v in lev[0].items() if j == j0},
                                {j: v for (i, j), v in lev[0].items() if i == i0})
                else:
                    # q = (t - s)^e g:  Taylor coefficients of g at s from those of q
                    g = _taylor(F.q, s, 2 * e)[e:]
                    zero = 0 * g[0]
                    gi = [1 / g[0]]
                    for k in range(1, e):
                        gi.append(-sum((g[j] * gi[k - j] for j in range(1, k + 1)), zero) / g[0])
                    lev = [dict() for _ in range(e)]
                    for key, (mult, p) in F.ent.items():
                        c = _taylor(p, s, e)
                        for m in range(1, mult + 1):
                            terms = [c[j] * gi[e - m - j] for j in range(e - m + 1)]
                            v = sum(terms, zero)
                            if exact:
                                if v != 0:
                                    lev[m - 1][key] = acb(v).mid()
                            else:
                                size = max((abs(complex(x.mid())) for x in terms if x.is_finite()), default=0.0)
                                lev[m - 1][key] = _accurate(v, need, size)
                    while lev and not lev[-1]:
                        lev.pop()
                if any(lev):
                    poles.append(PoleData(sa, complex(sa), real, F.apparent, lev, skel))
        poly = [{key: acb(c).mid() for key, c in row.items()} for row in exact_poly]
    finally:
        flint.ctx.prec = old
    return poles, poly


# ------------------------------------------------------------------------------- the series
@dataclass
class Series:
    plus: acb_mat                # S(1)
    minus: acb_mat               # S(-1)
    sums: list                   # weighted sums
    err: np.ndarray              # estimated absolute error of S(+-1), entry by entry
    order: int
    bits: int                    # fractional bits used


def _log2(x) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.log2(x)


def _units(L: np.ndarray):
    """Integer exponents e, f with e_i + f_j >= L_ij (L = log2 of the sizes, -inf: absent),
    with a small spread max(e_i + f_j - L_ij)."""
    n, m = L.shape
    fin = np.isfinite(L)
    e, f = np.zeros(n), np.zeros(m)
    lo = np.where(fin, L, np.inf)
    ri, ci = fin.any(axis=1), fin.any(axis=0)
    for _ in range(30):
        e[ri] = 0.5 * ((L - f)[ri].max(axis=1) + (lo - f)[ri].min(axis=1))
        f[ci] = 0.5 * ((L - e[:, None])[:, ci].max(axis=0) + (lo - e[:, None])[:, ci].min(axis=0))
    e[ri] = (L - f)[ri].max(axis=1)
    e, f = np.ceil(e).astype(int), np.ceil(f).astype(int)
    spread = float((e[:, None] + f[None, :] - np.where(fin, L, 0.0))[fin].max()) if fin.any() else 0.0
    return e, f, spread


def _man(x: arb):
    """(mantissa, exponent) of the midpoint."""
    m, e = x.mid().man_exp()
    return fmpz(m), int(e)


def _fix(me, sh: int) -> fmpz:
    """floor(m 2^(e + sh))."""
    m, e = me
    e += sh
    return m << e if e >= 0 else m >> (-e)


def _ldexp(m: int, e: int) -> arb:
    return arb((fmpz(m), fmpz(e))) if m else arb(0)


def _sparse_rows(G) -> list:
    return [[(l, fmpz(v)) for l, v in enumerate(row) if v] for row in G]


def _sparse_product(G, Y, m: int) -> list:
    """Entries, row by row, of G * Y (exact integers); G from _sparse_rows, Y with m columns."""
    nz = [[(g, y) for g, y in enumerate(row) if y] for row in Y]
    out = []
    for row in G:
        r = [_ZERO] * m
        for l, v in row:
            for g, y in nz[l]:
                r[g] += v * y
        out += r
    return out


def _dense_product(G, Y, m: int) -> list:
    return (G * fmpz_mat(Y)).entries()


_ZERO = fmpz(0)


def _clusters(poles, ratio: float) -> list:
    """Groups (lists of indices, at least two) of poles whose distance is below `ratio` times the
    distance to the nearest pole outside the group; the base point t = 0 counts as an outside point."""
    left, out = set(range(len(poles))), []
    pos = [p.sd for p in poles]
    pairs = sorted((abs(pos[i] - pos[j]), i, j) for i in left for j in left if i < j)
    group = {i: [i] for i in left}
    for d, i, j in pairs:
        if d == 0 or group[i] is group[j]:                    # d = 0: refused by Transporter._check_separation
            continue
        g = group[i] + group[j]
        size = max(abs(pos[x] - pos[y]) for x in g for y in g)
        far = min([abs(pos[x] - pos[y]) for x in g for y in left if y not in g] + [abs(pos[x]) for x in g])
        if size < ratio * far:
            for x in g:
                group[x] = g
    for g in {id(g): g for g in group.values()}.values():
        if len(g) > 1:
            out.append(sorted(g, key=lambda i: (-len(poles[i].levels), i)))
    return out


def _minus_transposed(lev: dict) -> dict:
    return {(l, i): -v for (i, l), v in lev.items()}


def _adjoint(p: PoleData) -> PoleData:
    """The pole in -A^T.  Where the solutions of the equation are analytic, those of the adjoint one have poles."""
    skel = None
    if p.skeleton:
        col, row = p.skeleton
        skel = ({l: -v for l, v in row.items()}, dict(col))
    return PoleData(p.s, p.sd, p.real, False, [_minus_transposed(x) for x in p.levels], skel)


def _newton_chain(poles, members, bits: int) -> list:
    """The partial fractions of the poles `members` as one nested sum

        sum_{s, m} A_{s,m} / (t - s)^m = sum_j C_j / ((t - z_1) ... (t - z_j)),

    z = the poles with their multiplicities.  Returns [(index of the pole z_j, C_j)].  For poles that
    nearly coincide the A_{s,m} are huge and cancel; the C_j are not and do not."""
    z = [i for i in members for _ in poles[i].levels]
    entries = sorted({k for i in members for lev in poles[i].levels for k in lev})
    d = min(abs(poles[i].sd - poles[j].sd) for i in members for j in members if i != j)
    old = flint.ctx.prec
    flint.ctx.prec = bits + 64 + int(2 * len(z) * max(0.0, -math.log2(d)))
    try:
        def times(p, s):                                      # p(t) (t - s), lowest coefficient first
            return [(x - s * y).mid() for x, y in zip([acb(0)] + p, p + [acb(0)])]
        # Q / (t - s)^m for every pole and level, Q = prod_j (t - z_j)
        cof = {}
        for i in members:
            for m in range(1, len(poles[i].levels) + 1):
                p, skip = [acb(1)], m
                for j in z:
                    if j == i and skip:
                        skip -= 1
                    else:
                        p = times(p, poles[j].s)
                cof[i, m] = p
        chain = [{} for _ in z]
        for key in entries:
            num = [acb(0)] * len(z)
            size = 0.0
            for (i, m), p in cof.items():
                v = poles[i].levels[m - 1].get(key)
                if v is not None:
                    size = max(size, abs(complex(v)))
                    for k, x in enumerate(p):
                        num[k] = num[k] + v * x
            for j in range(len(z) - 1, -1, -1):               # synthetic division by t - z_j
                s, q, r = poles[z[j]].s, [], acb(0)
                for x in reversed(num):
                    r = (r * s + x).mid()
                    q.append(r)
                rem = q.pop()
                num = q[::-1]
                if abs(complex(rem)) > size * 2.0 ** (-bits):
                    chain[j][key] = rem.mid()
    finally:
        flint.ctx.prec = old
    out = [(i, lev) for i, lev in zip(z, chain)]
    while out and not out[-1][1]:
        out.pop()
    return out


class SeriesKernel:
    """Partial-fraction data of one line DE and the series routine (see the module text)."""

    def __init__(self, de, prec: int, margin: int = 320, dual_of=None):
        """dual_of: the kernel of the equation dY/dt = A Y; this one is then for the adjoint equation
        dX/dt = -A^T X (its columns are the rows x of conditions with x(t) Y(t) = constant)."""
        self.n = de.n
        self.prec = prec
        self.de = de
        self.margin = margin
        self.max_data_bits = MAX_DATA_BITS * (prec + margin)
        self._dual = dual_of is not None
        self._load(prec + margin, dual_of)

    def _load(self, bits: int, source=None):
        """Coefficients from the exact differential equation, at `bits` bits."""
        self.data_bits = bits
        if source is None or source.data_bits < bits:
            self.poles, self.poly = partial_fractions(self.de, bits, bits - self.margin)
        else:
            self.poles, self.poly = source.poles, source.poly
        if self._dual:
            self.poles, self.poly = [_adjoint(p) for p in self.poles], [_minus_transposed(x) for x in self.poly]
        self._make_chains()
        self._order_masters()
        self._build_states()

    def _make_chains(self):
        """self.chains: lists of (pole, coefficient matrix); one per pole, or one per cluster of close poles."""
        groups = _clusters(self.poles, CLUSTER)
        used = {i for g in groups for i in g}
        self.chains = [[(i, lev) for lev in p.levels] for i, p in enumerate(self.poles)
                       if i not in used and not p.skeleton]
        self.chains += [_newton_chain(self.poles, g, self.data_bits) for g in groups]
        self.simple = [i for i, p in enumerate(self.poles) if i not in used and p.skeleton]

    def _order_masters(self):
        """Support of the propagator and column groups of similar support."""
        n = self.n
        dep = np.eye(n, dtype=bool)
        for D in [lev for p in self.poles for lev in p.levels] + self.poly:
            for (i, l) in D:
                dep[i, l] = True
        while True:
            new = (dep.astype(np.int64) @ dep.astype(np.int64)) > 0
            if (new == dep).all():
                break
            dep = new
        self.support = dep                                   # entries that can be non-zero
        self.uses = np.zeros(n)                              # entries of the equation that read master l
        for keys in [lev for chain in self.chains for _, lev in chain] + self.poly:
            for _, l in keys:
                self.uses[l] += 1
        for ip in self.simple:
            for l in self.poles[ip].skeleton[1]:
                self.uses[l] += 1
        order = sorted(range(n), key=lambda i: (int(dep[i].sum()), i))
        # diagonal blocks (masters that depend on each other), every block after those it depends on
        self.blocks, seen = [], set()
        for i in order:
            if i not in seen:
                b = [int(j) for j in np.nonzero(dep[i] & dep[:, i])[0]]
                seen.update(b)
                self.blocks.append(b)
        cols = sorted(range(n), key=lambda j: (tuple(~dep[order, j]), j))
        self.groups = [cols[a:a + GROUP] for a in range(0, n, GROUP)]

    def _build_states(self):
        """States: for a pole s the series Z^(m) = (eta/(t-s)) (A_{s,m} eta^-m S + Z^(m+1)), stored
        as Z = gamma Zhat with gamma = eta/(c-s); then
            Zhat^(m)_k = [A_{s,m} eta^-m S_k] + gamma Zhat^(m+1)_k - (h/(c-s)) Zhat^(m)_{k-1},
        and h gamma Zhat^(1) is the contribution of the pole to dS/dv.  Close poles share one chain with a
        different pole at every link (_newton_chain); gamma is then that of the pole of Z^(m+1).  For the polynomial part a
        Horner scheme of the same form, W_j = A_j S + t W_{j+1}, with t in units tau.
        eta and tau are powers of two close to |h| and max(|c|, |h|)."""
        st = []                    # (pole index or -1, level, {l: acb}, up, {i: acb or None}, row)
        for ip in self.simple:
            col, row = self.poles[ip].skeleton
            st.append((ip, 1, row, -1, col, -1))
        for chain in self.chains:
            above = {}
            for m in range(len(chain), 0, -1):
                ip, lev = chain[m - 1]
                now = {}
                for i in sorted({i for i, _ in lev} | set(above)):
                    now[i] = len(st)
                    st.append((ip, m, {l: v for (a, l), v in lev.items() if a == i},
                               above.get(i, -1), {i: None} if m == 1 else {}, i))
                above = now
        above = {}
        for j in range(len(self.poly) - 1, -1, -1):
            lev = self.poly[j]
            now = {}
            for i in sorted({i for i, _ in lev} | set(above)):
                now[i] = len(st)
                st.append((-1, j, {l: v for (a, l), v in lev.items() if a == i},
                           above.get(i, -1), {i: None} if j == 0 else {}, i))
            above = now
        self.states = st
        ns = len(st)
        gi, gl, gv = [], [], []
        for q, s in enumerate(st):
            for l, v in s[2].items():
                gi.append(q)
                gl.append(l)
                gv.append(v)
        self.nnz = len(gv)
        self._gi, self._gl = np.array(gi, int), np.array(gl, int)
        self._g_val = np.array([complex(v) for v in gv], complex)
        self._g_man = [(_man(v.real), None if v.imag == 0 else _man(v.imag)) for v in gv]
        self._pole = np.array([s[0] for s in st], int)
        self._level = np.array([s[1] for s in st], int)
        self._up = np.array([s[3] for s in st], int)
        self._row = np.array([s[5] for s in st], int)
        self.real_poles = all(p.real for p in self.poles)
        depth = np.zeros(ns, int)
        for q, s in enumerate(st):                 # up index < q by construction
            if s[3] >= 0:
                depth[q] = depth[s[3]] + 1
        self._layers = [np.nonzero(depth == d)[0] for d in range(depth.max() + 1)] if ns else []

    def inverse(self, X: acb_mat) -> acb_mat:
        """Inverse of a matrix with the zeros of a propagator, block by block.  Pivoting is confined to
        the diagonal blocks: an elimination that mixes blocks of very different size loses many
        digits."""
        n, x = self.n, X.tolist()
        out = [None] * n
        done = []
        for b in self.blocks:
            rhs = acb_mat([[int(i == j) for j in range(n)] for i in b])
            dep = [j for j in done if any(self.support[i, j] for i in b)]
            if dep:
                rhs = rhs - acb_mat([[x[i][j] for j in dep] for i in b]) * acb_mat([out[j] for j in dep])
            sol = self._solve(acb_mat([[x[i][j] for j in b] for i in b]), rhs.mid()).mid().tolist()
            for i, r in zip(b, sol):
                out[i] = [v if self.support[i, j] else acb(0) for j, v in enumerate(r)]
            done += b
        return acb_mat(out)

    def _solve(self, B: acb_mat, rhs: acb_mat) -> acb_mat:
        """B^-1 rhs; with the option `tuned` the error bounds are looked at, and the elimination is repeated with
        more digits if they are too large."""
        if not options.tuned:
            return B.solve(rhs)
        for more in (0, 128, 512):
            try:
                with extra_precision(flint.ctx.prec + more):
                    sol = B.solve(rhs)
            except ZeroDivisionError:
                if more == 512:
                    raise
                continue
            size = max((float(abs(v).mid()) for v in sol.entries()), default=0.0)
            if math.isfinite(size) and all(float(v.real.rad()) + float(v.imag.rad()) <= size * 2.0 ** (-self.prec - 24) for v in sol.entries()):
                break
        return sol

    # -------------------------------------------------------------------- one series
    def run_on(self, X: acb_mat, c: acb, h: acb, radius: float = math.inf):
        """S(1) X for the columns X (n x m) instead of the full matrix: (result, estimated absolute error).  Only
        in compiled code; None without it."""
        x = X.tolist()
        Xd = np.array([[complex(v) for v in row] for row in x])
        if not np.isfinite(Xd).all():
            raise KernelError("the columns exceed the range of double precision")
        if not self.states:
            return X, np.zeros(Xd.shape)
        if not options.compiled or compiled.library("_ckern") is None:
            return None
        cd, hd = complex(c), complex(h)
        real = bool(c.imag == 0) and bool(h.imag == 0) and self.real_poles and not any(v.imag != 0 for row in x for v in row)
        cexp, abw, dbl = self._coefficients(c, h)
        zero = np.array([[bool(v == 0) for v in row] for row in x])
        support = (self.support.astype(np.int64) @ (~zero).astype(np.int64)) > 0
        Lmax, Zmax, Sd, noise = self._prerun(cexp, *dbl, Xd)
        if noise == math.inf:
            raise KernelError(f"the double-precision run of the series at {cd} is lost in rounding errors")
        man = [[(_man(v.real), _man(v.imag)) for v in row] for row in x]
        try:
            r = self._fixed((cexp, abw, dbl, real, cd, hd, radius), _log2(Lmax), _log2(Zmax), self.prec, None, None,
                            columns=(man, support))
        except _MoreBits as e:
            self._load(e.args[0])
            return self.run_on(X, c, h, radius)
        if not self._deviation(r, Sd, 0.0) <= max(1e-6, 1e3 * noise):
            raise KernelError(f"two runs of the series disagree at {cd}")
        return r.plus, r.err

    def growth(self, c: complex, h: complex) -> float:
        """Largest |h/(c - s)| over the apparent poles (rounding errors grow like its powers)."""
        return max((abs(h) / max(abs(c - p.sd), 1e-300) for p in self.poles if p.apparent), default=0.0)

    def _coefficients(self, c: acb, h: acb):
        """Scaled coefficients of the recurrence at c for the step h: powers of two per state, (a, b, w) per pole
        (last entry: polynomial part) and their double-precision values."""
        cd, hd = complex(c), complex(h)
        kh = int(round(math.log2(abs(hd))))                              # eta = 2^kh
        kt = int(round(math.log2(max(abs(cd), abs(hd)))))                # tau = 2^kt
        old = flint.ctx.prec
        flint.ctx.prec = self.data_bits
        try:
            a, b, w = [], [], []                             # per pole; last entry: polynomial part
            for p in self.poles:
                g = acb(2) ** kh / (c - p.s)
                a.append(g.mid())
                b.append((-h / (c - p.s)).mid())
                w.append((h * g).mid())
            a.append((c * acb(2) ** (-kt)).mid())
            b.append((h * acb(2) ** (-kt)).mid())
            w.append((h * acb(2) ** (-kh)).mid())
            # h g = (h/(c-s)) eta is small like eta: move one power of eta into the coefficients
            w = [(x * acb(2) ** (-kh)).mid() for x in w[:-1]] + [w[-1]]
        finally:
            flint.ctx.prec = old
        # power of two on the coefficients of a state: eta (A_{s,m} eta^-m), eta (A_j tau^j)
        cexp = np.where(self._pole >= 0, kh * (1 - self._level), kt * self._level + kh)
        return cexp, (a, b, w), tuple(np.array([complex(x) for x in v]) for v in (a, b, w))

    def run(self, c: acb, h: acb, weights=None, radius: float = math.inf, groups=None) -> Series:
        """Series at c with step h; both exact.  weights: function K -> list of weight
        sequences (lists of K acb of size up to about one), or None.  radius: distance from c to
        the nearest singular point that is not apparent (used to estimate the order).
        groups: number g_i of the group of row i; then weights returns for every sum a list of
        sequences, one per group, and row i uses the sequence g_i."""
        prec = self.prec
        cd, hd = complex(c), complex(h)
        real = bool(c.imag == 0) and bool(h.imag == 0) and self.real_poles
        cexp, (a, b, w), (ad, bd, wd) = self._coefficients(c, h)
        Lmax, Zmax, Sd, noise = self._prerun(cexp, ad, bd, wd)
        L, Zl, Serr = _log2(Lmax), _log2(Zmax), 0.0
        step = (cexp, (a, b, w), (ad, bd, wd), real, cd, hd, radius)
        try:
            r, measured = None, noise == math.inf
            if not measured:
                try:
                    r = self._fixed(step, L, Zl, prec, weights, groups)
                except KernelError:
                    pass                                      # perhaps because of wrong sizes
                if r is None or noise > DOUBLE_NOISE or not self._deviation(r, Sd, Serr) <= max(1e-6, 1e3 * noise):
                    measured = True                           # the double run is lost in rounding errors
            if measured:
                L, Zl, Sd, Serr = self._measure(step, L, Zl)
                if r is None or self._too_coarse(r, self._scales(step, L, Zl, prec)):
                    r = self._fixed(step, L, Zl, prec, weights, groups)
                dev = self._deviation(r, Sd, Serr)
                if not dev <= 1e-6:
                    raise KernelError(f"two runs of the series disagree by {dev:.1e} at {cd}")
        except _MoreBits as x:
            self._load(x.args[0])
            return self.run(c, h, weights, radius, groups)
        return Series(r.plus, r.minus, r.sums, r.err, r.order, r.p)

    @staticmethod
    def _deviation(r, S, err) -> float:
        """Largest difference of the sum of the run r from S beyond err, in the units of r."""
        X = np.array([[complex(x) for x in q] for q in r.plus.tolist()])
        with np.errstate(invalid="ignore", over="ignore"):
            return float(((np.abs(X - S) - err) * np.exp2(-r.units.astype(float))).max())

    def _measure(self, step, L, Zl):
        """Sizes of the terms and of the states (log2), the sum and its error from a run with MEASURE_BITS
        bits.  The sizes given only have to be upper bounds; they may be far too large."""
        sizes = [np.where(np.eye(self.n) > 0, 0.0, -np.inf), np.full(Zl.shape, -np.inf)]
        r = self._fixed(step, L, Zl, MEASURE_BITS, None, None, sizes)
        Y, Z = sizes
        Y = np.where(np.isfinite(L), np.maximum(Y, r.units - r.p), Y)
        S = np.array([[complex(x) for x in q] for q in r.plus.tolist()])
        return Y, Z, S, 2 * r.err

    def _too_coarse(self, r, s) -> bool:
        """Were the sizes used in the run r so much too large that it stopped early or rounded too much?"""
        ref = lambda x: np.maximum(x.L, x.units - MAX_SPREAD)
        low = lambda x: (x.ez[:, None] + x.f[None, :] - x.p)[self._row < 0]
        d = [(ref(r) - ref(s)).max(), ((r.units - r.p) - (s.units - s.p)).max()]
        if (self._row < 0).any():
            d.append((low(r) - low(s)).max())
        return max(d) > 8

    def _scales(self, step, L, Zl, prec):
        """Units e_i + f_j of the terms, ez_q + f_j of the states, expected order and working bits."""
        ns = len(self.states)
        _, _, _, _, cd, hd, radius = step
        e, f, spread = _units(L)
        ez = np.where(self._row >= 0, e[self._row], 0) if ns else np.zeros(0, int)
        hz = 0.0                                              # states larger than the units of their row
        if ns:
            top = (Zl - f).max(axis=1)
            for q in range(ns):
                if math.isfinite(top[q]):
                    if self._row[q] < 0:
                        ez[q] = int(math.ceil(top[q]))
                    else:
                        hz = max(hz, float(top[q] - ez[q]))
        rho = min(0.97, abs(hd) / radius)
        K0 = int(math.ceil(prec / math.log2(1 / rho))) + 12 if rho > 1e-30 else 12
        amp = max(0.0, float((e + f).max())) if len(e) == len(f) and np.isfinite(np.diag(L)).all() else 0.0      # unit entries
        beta = self.growth(cd, hd)
        grow = 0.0 if beta <= 1 else math.log2(beta) * 1.3 * K0
        p = int(math.ceil(prec + GUARD + min(max(spread, 0.0), MAX_SPREAD) + amp + hz + grow
                          + math.log2(ns + 1)))
        return SimpleNamespace(L=L, e=e, f=f, ez=ez, hz=hz, K0=K0, amp=amp, grow=grow, p=p, units=e[:, None] + f[None, :])

    def _fixed(self, step, L, Zl, prec, weights, groups, sizes=None, columns=None):
        """The recurrence in packed fixed-point numbers with prec bits; L, Zl: log2 of the sizes of the terms and
        of the states.  sizes: two arrays that receive the sizes found.  columns: (numbers, support) of the initial
        columns instead of the unit matrix (compiled code only)."""
        n, st, ns = self.n, self.states, len(self.states)
        cexp, (a, b, w), (ad, bd, wd), real, cd, hd, radius = step
        s = self._scales(step, L, Zl, prec)
        e, f, ez, hz, K0, amp, grow, p = s.e, s.f, s.ez, s.hz, s.K0, s.amp, s.grow, s.p
        gi, gl = self._gi, self._gl
        shift = (cexp[gi] + e[gl] - ez[gi]).astype(int) if ns else np.zeros(0, int)
        with np.errstate(divide="ignore"):
            lc = _log2(abs(self._g_val)) + shift
        outs, lo = [], [0.0]
        for q, state in enumerate(st):
            if self._row[q] < 0:
                o = []
                for i, v in state[4].items():
                    sh = int(ez[q] - e[i])
                    o.append((i, _fix(_man(v.real), p + sh), 0 if v.imag == 0 else _fix(_man(v.imag), p + sh)))
                    lo.append(math.log2(max(abs(complex(v)), 1e-300)) + sh)
                outs.append(o)
            else:
                outs.append(next(iter(state[4])) if state[4] else None)
        cmax = max([0.0, max(lo)] + ([float(lc.max())] if ns else []))
        need = p + int(math.ceil(cmax)) + 9
        if self.data_bits < need <= self.max_data_bits:
            raise _MoreBits(min(need + 256, self.max_data_bits))
        if need > self.data_bits:
            raise KernelError(f"the series at {cd} needs {p} bits with coefficients of size 2^{cmax:.0f}, "
                              "more than the coefficients carry")
        G = [[0] * n for _ in range(ns)]
        Gi = None if all(m[1] is None for m in self._g_man) else [[0] * n for _ in range(ns)]
        for t, (q, l, sh) in enumerate(zip(gi.tolist(), gl.tolist(), shift.tolist())):
            re, im = self._g_man[t]
            G[q][l] = _fix(re, p + sh)
            if im is not None:
                Gi[q][l] = _fix(im, p + sh)
        big = max(1.0, abs(ad).max(), abs(bd).max(), abs(wd).max())
        # digit width: products carry 2p fractional bits; the rest is headroom for the integer part
        W = 2 * p + int(math.ceil(cmax + math.log2(big * 4 * (ns + n + 2)) + hz)) + 12
        fx = lambda x: (_fix(_man(x.real), p), _fix(_man(x.imag), p))
        pr = _Packing(self.groups, p, W)
        S = None
        if options.compiled and sizes is None and ns:
            S = compiled.series_loop(sys.modules[__name__], self, pr, real, G, Gi, outs, [fx(x) for x in a], [fx(x) for x in b],
                                     [fx(x) for x in w], e, f, weights, groups, K0, L, hz, prec, compiled.threads(),
                                     *(columns or ()))
        support = self.support if columns is None else columns[1]
        if S is None and columns is not None:
            raise KernelError(f"the compiled series at {cd} failed")
        S = S or self._loop(pr, real, G, Gi, outs, [fx(x) for x in a], [fx(x) for x in b], [fx(x) for x in w],
                       e, f, weights, groups, K0, L, cd, hz, prec, None if sizes is None else (*sizes, ez))
        Sp, Sm, sums, k, t_last, units = S
        plus, minus = self._unpack(pr, Sp, p, units, real, support), None if columns else self._unpack(pr, Sm, p, units, real, support)
        sums = [self._unpack(pr, M, 2 * p, units, rl, support) for M, rl in sums]
        # the check column must be the signed sum of the others up to rounding
        off = max(pr.off)
        if off > amp + hz + grow + math.log2(4 * (k + 1) * (ns + n + 1) * n) + 8:
            raise KernelError(f"overflow of a packed digit at {cd}: the check column is off by 2^{off:.0f} units")
        if sizes is not None:
            L = sizes[0]
        size = np.exp2(np.where(support, np.maximum(L, units - MAX_SPREAD), -np.inf))
        err = 3 * size * 2.0 ** max(t_last, -1000.0)
        err += np.where(support, np.exp2(units + amp + hz + grow + math.log2(4 * (k + 1)) - p), 0.0)
        s.plus, s.minus, s.sums, s.err, s.order = plus, minus, sums, err, k
        return s

    def _prerun(self, cexp, a, b, w, X=None):
        """The recurrence in double precision, until the terms have dropped by 10^-9 (or the
        rounding errors dominate).  Returns the largest term per entry, the same for the
        states, the sum S(1) and its relative error; the error is inf if the terms grew beyond
        2^DOUBLE_LIMIT, which rounding errors cause where large coefficients cancel."""
        n, ns = self.n, len(self.states)
        if ns == 0:
            return np.eye(n), np.zeros((0, n)), np.eye(n, dtype=complex), 1e-15
        G = csr_matrix((self._g_val * np.exp2(cexp[self._gi].astype(float)), (self._gi, self._gl)), shape=(ns, n))
        oi, oq, ov = [], [], []
        for q, s in enumerate(self.states):
            for i, v in s[4].items():
                oi.append(i)
                oq.append(q)
                ov.append((1.0 if v is None else complex(v)) * w[self._pole[q]])
        B = csr_matrix((ov, (oi, oq)), shape=(n, ns))
        up = self._up
        aq, bq = a[self._pole[up]][:, None], b[self._pole][:, None]
        prev = np.where(self._pole >= 0, np.arange(ns), up)
        bq = np.where(prev[:, None] >= 0, bq, 0)
        Y = np.eye(n, dtype=complex) if X is None else X.astype(complex)
        Z = np.zeros((ns, Y.shape[1]), complex)
        S = Y.copy()
        Ym, Zm = np.abs(Y), np.zeros(Z.shape)
        growth = max([1.0] + [abs(x) for p, x in zip(self.poles, b[:-1]) if p.apparent])
        noise, small, r = 1e-15, 0, 1.0
        for k in range(400):
            Zn = G @ Y + bq * Z[prev]
            for lay in self._layers[1:]:
                Zn[lay] += aq[lay] * Zn[up[lay]]
            Y = (B @ Zn) / (k + 1)
            Ya = np.abs(Y)
            if not Ya.max() < 2.0 ** DOUBLE_LIMIT:
                if k < 8:
                    raise KernelError("overflow in the double-precision estimate of the series")
                return Ym, Zm, S, math.inf
            Z = Zn
            S += Y
            np.maximum(Ym, Ya, out=Ym)
            np.maximum(Zm, np.abs(Z), out=Zm)
            noise *= growth
            r = float(np.max(Ya / np.where(Ym > 0, Ym, 1.0)))
            small = small + 1 if r < 1e-9 else 0
            if small >= 2 or noise > 1e-7:
                break
        if not np.isfinite(S).all():
            raise KernelError("overflow in the double-precision estimate of the series")
        return Ym, Zm, S, max(noise, r)

    def _loop(self, pr, real, G, Gi, outs, af, bf, wf, e, f, weights, groups, K0, L, cd, hz, prec, sizes=None):
        n, ns = self.n, len(self.states)
        p, W, rnd, ng = pr.p, pr.W, pr.round, len(self.groups) + 1            # last: check column
        gr = range(ng)
        zero = fmpz(0)
        zrow = [zero] * ng
        units = e[:, None] + f[None, :]
        Yr, Yi = [list(zrow) for _ in range(n)], [list(zrow) for _ in range(n)]
        for g, grp in enumerate(self.groups):
            for t, j in enumerate(grp):
                Yr[j][g] = fmpz(1 << (p - int(units[j, j]) + W * t))
                Yr[j][-1] = fmpz(pr.signs[j] << (p - int(units[j, j])))
        Sp, Sm = [[list(r) for r in Yr], [list(r) for r in Yi]], [[list(r) for r in Yr], [list(r) for r in Yi]]
        Kcap = 3 * K0 + 60
        wts = weights(Kcap + 8) if weights else []
        if groups is None:
            groups, wts = [0] * n, [[ws] for ws in wts]
        wfx = [[[(_fix(_man(x.real), p), _fix(_man(x.imag), p)) for x in ws] for ws in per] for per in wts]
        Ws = [[[list(zrow) for _ in range(n)], [list(zrow) for _ in range(n)]] for _ in wts]

        def add_weights(k):
            for per, (Mr, Mi) in zip(wfx, Ws):
                for i in range(n):
                    wr, wi = per[groups[i]][k]
                    mr, mi = Mr[i], Mi[i]
                    for g in gr:
                        yr, yi = Yr[i][g], Yi[i][g]
                        if yr:
                            if wr:
                                mr[g] += wr * yr
                            if wi:
                                mi[g] += wi * yr
                        if yi:
                            if wr:
                                mi[g] += wr * yi
                            if wi:
                                mr[g] -= wi * yi

        full, done, coeff = pr, [], (G, Gi, af, bf, wf, wfx)

        def taper(k):
            """Terms of order k and later are at most 2^-s: the same integers are kept, but the
            coefficients need s bits less and the digits 2 s.  Returns False if that gains little."""
            nonlocal pr, rnd, Yr, Yi, Zr, Zi, Sp, Sm, Ws, Gm, Gmi, info, wf, wfx, skel
            parts = [pr.digits(X, n) for X in ((Yr, Zr) if real else (Yr, Yi, Zr, Zi))]
            top = [max((x.bit_length() for r in X for x in r), default=0) for X in parts]
            ny = 1 if real else 2
            need = max(max(top[:ny]), max(top[ny:]) - int(math.ceil(hz)))
            if need > pr.p:
                raise KernelError(f"the terms of the series at {cd} grow again after order {k}")
            q = max(48, need + TAPER_MARGIN)
            if q > pr.p - max(16, p // (2 * TAPER)):
                return
            done.append((pr, Sp, Sm, Ws))
            pr = _Packing(self.groups, q, W - 2 * (p - q), full.off)
            rnd = pr.round
            new = [pr.pack(X) for X in parts]
            if real:
                Yr, Zr = new
            else:
                Yr, Yi, Zr, Zi = new
            Sp, Sm = ([[list(zrow) for _ in range(n)] for _ in range(2)] for _ in range(2))
            Ws = [[[list(zrow) for _ in range(n)] for _ in range(2)] for _ in Ws]
            d = p - q
            G, Gi, a, b, wf, wx = coeff
            cut = lambda v: [(x >> d, y >> d) for x, y in v]
            a, b, wf = cut(a), cut(b), cut(wf)
            wfx = [[cut(ws) for ws in per] for per in wx]
            make = lambda X: None if X is None else ([[(l, v >> d) for l, v in row] for row in _sparse_rows(X)] if sparse
                                                     else fmpz_mat([[v >> d for v in row] for row in X]))
            Gm, Gmi = make(G), make(Gi)
            info = [(x, u, v, a[pole[u]], b[pole[x]]) for x, u, v, _, _ in info]
            skel = [(x, ip, [(i, vr >> d, vi >> d) for i, vr, vi in outs[x]]) for x, ip, _ in skel]

        def collect():
            """The sums of all stages in the units and the packing of the first one."""
            nonlocal Sp, Sm, Ws
            done.append((pr, Sp, Sm, Ws))
            if len(done) == 1:
                return
            def total(get, weighted):
                acc = None
                for P, *X in done:
                    d = P.digits(get(X), n, P.p if weighted else 0)
                    if weighted and P.p < p:
                        d = [[x << (p - P.p) for x in r] for r in d]
                    acc = d if acc is None else [[x + y for x, y in zip(r, t)] for r, t in zip(acc, d)]
                return full.pack(acc)
            Sp, Sm = ([total(lambda X: X[j][part], False) for part in range(2)] for j in range(2))
            Ws = [[total(lambda X: X[2][m][part], True) for part in range(2)] for m in range(len(Ws))]

        def finish(k, t):
            collect()
            return Sp, Sm, [(M, real and all(x[1] == 0 for ws in per for x in ws)) for M, per in zip(Ws, wfx)], k, t, units

        if wts:
            add_weights(0)
        if ns == 0:
            return finish(0, -1000.0)
        # exact integer product G * Y; the sparse form returns the same integers as the dense one
        m = (W * min(GROUP, n) / 64) * (p / 64)
        limit = max(SPARSE_DENSITY, m / (m + SPARSE_LIMBS)) if SPARSE_DENSITY else 0       # 0: always dense
        sparse = self.nnz < limit * ns * n
        prod = _sparse_product if sparse else _dense_product
        Gm = _sparse_rows(G) if sparse else fmpz_mat(G)
        Gmi = None if Gi is None else _sparse_rows(Gi) if sparse else fmpz_mat(Gi)
        up, pole = self._up.tolist(), self._pole.tolist()
        info = [(q, up[q], q if pole[q] >= 0 else up[q], af[pole[up[q]]], bf[pole[q]])
                for lay in self._layers for q in lay.tolist()]
        direct = [[] for _ in range(n)]
        skel = []
        for q in range(ns):
            if isinstance(outs[q], int):
                direct[outs[q]].append((q, pole[q]))
            elif outs[q] is not None:
                skel.append((q, pole[q], outs[q]))
        Zr, Zi = [zrow] * ns, [zrow] * ns
        k, prev_t = 0, None

        def axpy(row, c, z):
            return [x + c * y if y else x for x, y in zip(row, z)]

        def cxpy(rr, ri, cr, ci, zr, zi):
            return ([x + cr * s - ci * t if (s or t) else x for x, s, t in zip(rr, zr, zi)],
                    [x + cr * t + ci * s if (s or t) else x for x, s, t in zip(ri, zr, zi)])

        while True:
            # ---- one order: states from S_k, then S_{k+1} from the states
            inv = k + 1
            if real:
                R = prod(Gm, Yr, ng)
                Zn = [None] * ns
                for q, u, pv, (ar, _), (br, _) in info:
                    row = R[q * ng:(q + 1) * ng]
                    if pv >= 0:
                        row = axpy(row, br, Zr[pv])
                    if u >= 0:
                        row = axpy(row, ar, Zn[u])
                    Zn[q] = rnd(row)
                Zr = Zn
                wk = [x[0] // inv for x in wf]
                extra = [zrow] * n
                for q, ip, o in skel:
                    X = rnd([wk[ip] * z for z in Zr[q]])
                    for i, vr, _ in o:
                        extra[i] = axpy(extra[i], vr, X)
                Yr = []
                for i in range(n):
                    row = extra[i]
                    for q, ip in direct[i]:
                        row = axpy(row, wk[ip], Zr[q])
                    Yr.append(rnd(row))
            else:
                Ym = [x + y for x, y in zip(Yr, Yi)]
                R = prod(Gm, Ym, 2 * ng)
                R2 = prod(Gmi, Ym, 2 * ng) if Gmi is not None else None
                Znr, Zni = [None] * ns, [None] * ns
                for q, u, pv, (ar, ai), (br, bi) in info:
                    o = 2 * q * ng
                    rr, ri = R[o:o + ng], R[o + ng:o + 2 * ng]
                    if R2 is not None:
                        rr = [x - y for x, y in zip(rr, R2[o + ng:o + 2 * ng])]
                        ri = [x + y for x, y in zip(ri, R2[o:o + ng])]
                    if pv >= 0:
                        rr, ri = cxpy(rr, ri, br, bi, Zr[pv], Zi[pv])
                    if u >= 0:
                        rr, ri = cxpy(rr, ri, ar, ai, Znr[u], Zni[u])
                    Znr[q], Zni[q] = rnd(rr), rnd(ri)
                Zr, Zi = Znr, Zni
                wk = [(x[0] // inv, x[1] // inv) for x in wf]
                exr, exi = [zrow] * n, [zrow] * n
                for q, ip, o in skel:
                    Xr, Xi = cxpy(zrow, zrow, *wk[ip], Zr[q], Zi[q])
                    Xr, Xi = rnd(Xr), rnd(Xi)
                    for i, vr, vi in o:
                        exr[i], exi[i] = cxpy(exr[i], exi[i], vr, vi, Xr, Xi)
                Yr, Yi = [], []
                for i in range(n):
                    rr, ri = exr[i], exi[i]
                    for q, ip in direct[i]:
                        rr, ri = cxpy(rr, ri, *wk[ip], Zr[q], Zi[q])
                    Yr.append(rnd(rr))
                    Yi.append(rnd(ri))
            k += 1
            odd = k & 1
            for part, Y in ((0, Yr), (1, Yi))[:1 if real else 2]:
                P, M = Sp[part], Sm[part]
                for i, y in enumerate(Y):
                    if any(y):
                        P[i] = [s + x for s, x in zip(P[i], y)]
                        M[i] = [s - x for s, x in zip(M[i], y)] if odd else [s + x for s, x in zip(M[i], y)]
            if wts:
                add_weights(k)
            if sizes is not None:
                for M, X, u in ((sizes[0], (Yr, Yi), units), (sizes[1], (Zr, Zi), sizes[2][:, None] + f[None, :])):
                    np.maximum(M, pr.magnitude(X[:1] if real else X, n) - p + u, out=M)
            elif TAPER and k < 0.9 * K0 and k % max(4, K0 // TAPER) == 0:
                taper(k)
            # ---- truncation: every entry small compared with its largest term
            if k % 4 == 0 and (k >= 0.85 * K0 or k % 24 == 0):
                mag = pr.magnitude((Yr,) if real else (Yr, Yi), n) - p + units
                if sizes is None:
                    ref = np.maximum(L, units - MAX_SPREAD)
                else:                          # L may be far too large; entries lost in rounding do not count
                    ue, uf, _ = _units(sizes[0])
                    ref = np.maximum(np.maximum(sizes[0], ue[:, None] + uf[None, :] - MAX_SPREAD), units - p + prec + 20)
                t = float((mag - ref).max())
                if t < -prec - 6 and prev_t is not None and prev_t < -0.8 * prec:
                    return finish(k, t)
                prev_t = t
                if k >= Kcap:
                    raise KernelError(f"Taylor series at {cd} does not converge (order {k}, last terms 2^{t:.0f})")

    def _unpack(self, pr, parts, bits, units, real, support) -> acb_mat:
        n = self.n
        old = flint.ctx.prec
        if isinstance(parts[0], compiled.Digits):
            flint.ctx.prec = self.data_bits
            try:
                return compiled.unpack(parts, units, support, real)
            finally:
                flint.ctx.prec = old
        re = pr.digits(parts[0], n, bits - pr.p)
        im = None if real else pr.digits(parts[1], n, bits - pr.p)
        flint.ctx.prec = self.data_bits
        try:
            out = []
            for i in range(n):
                ex = [int(u) - bits for u in units[i]]
                if im is None:
                    out.append([acb(_ldexp(x, u)) for x, u in zip(re[i], ex)])
                else:
                    out.append([acb(_ldexp(x, u), _ldexp(y, u)) for x, y, u in zip(re[i], im[i], ex)])
            return acb_mat(out)
        finally:
            flint.ctx.prec = old


class _Packing:
    """Rows of signed fixed-point numbers (p fractional bits) packed into integers with digits of W bits.
    The last integer of a row is the check column, a sum of all digits with fixed signs.  It goes through the
    same recurrence but holds one number, so it cannot overflow; `digits` compares it with the digits and
    appends log2 of the largest difference to the list `off`."""

    def __init__(self, groups, p: int, W: int, off=None):
        self.groups, self.p, self.W = groups, p, W
        ones = [sum(1 << (W * t) for t in range(len(g))) for g in groups]
        self.BI = [fmpz(o * ((1 << (W - 1)) + (1 << (p - 1)))) for o in ones]
        self.MA = [fmpz(o * ((1 << (W - p)) - 1)) for o in ones]
        self.BO = [fmpz(o * (1 << (W - 1 - p))) for o in ones]
        self.half = [o * (1 << (W - 1)) for o in ones]
        self.signs = [1 if x else -1 for x in np.random.default_rng(7).integers(0, 2, sum(map(len, groups)))]
        self.BI.append(fmpz(1 << (p - 1)))
        self.MA.append(fmpz(-1))
        self.BO.append(fmpz(0))
        self.off = [0.0] if off is None else off

    def round(self, row):
        """Products (2p fractional bits) back to p fractional bits, all digits at once."""
        p = self.p
        return [(((z + b) >> p) & m) - o if z else z for z, b, m, o in zip(row, self.BI, self.MA, self.BO)]

    def digits(self, rows, n: int, extra: int = 0):
        """Signed digits as an (rows) x n list of Python integers; extra: fractional bits beyond p."""
        W, mask, half = self.W, (1 << self.W) - 1, 1 << (self.W - 1)
        out = []
        for r in rows:
            o = [0] * n
            for x, off, grp in zip(r, self.half, self.groups):
                if x:
                    x = int(x) + off
                    for t, j in enumerate(grp):
                        o[j] = ((x >> (W * t)) & mask) - half
            d = abs(int(r[-1]) - sum(x if s > 0 else -x for x, s in zip(o, self.signs)))
            if d:
                self.off.append(d.bit_length() - extra)
            out.append(o)
        return out

    def pack(self, digits) -> list:
        """Rows of signed digits (as returned by `digits`) as rows of packed integers."""
        W, out = self.W, []
        for r in digits:
            row = []
            for grp in self.groups:
                x = 0
                for t, j in enumerate(grp):
                    if r[j]:
                        x += r[j] << (W * t)
                row.append(fmpz(x) if x else _ZERO)
            row.append(fmpz(sum(x if s > 0 else -x for x, s in zip(r, self.signs))))
            out.append(row)
        return out

    def magnitude(self, parts, n: int) -> np.ndarray:
        """Bit lengths of the digits (largest over the parts), -inf for zero."""
        M = None
        for Y in parts:
            X = np.array([[x.bit_length() for x in r] for r in self.digits(Y, n)], dtype=float)
            M = X if M is None else np.maximum(M, X)
        return np.where(M > 0, M, -np.inf)
