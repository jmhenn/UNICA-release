"""Exact test: is a singular point of a line DE a regular singular point?

The conditions of unica are statements about regular singular points.  There every solution
is a finite sum of terms (t - t0)^rho log^k(t - t0) with convergent series as coefficients,
and the loop matrix determines the exponents.  A simple pole of A is always regular.  A pole
of higher order may be regular (a Fuchsian system after a rational change of basis) or
irregular (solutions such as exp(1/t)); the pole order alone does not decide this.

Method for dI/dt = A(t) I with A over Q(t) and I a column of functions.  All steps are exact.
The sign and the index order of A matter: -A or the transposed matrix can have the opposite
verdict, so an equation written as dI/dt = -A I or for a row I must be converted first.

1. A is block triangular in the order of its strongly connected components.  A point is
   regular for the system if and only if it is regular for every diagonal block.
2. For a block B of size n with a pole of order r > 1 at the irreducible polynomial f, let O
   be the local ring at f and  D c = f (c' + c B)  on row vectors c, so that
   f d/dt (c.I) = (D c).I.  Take L_0 = O^n and L_(k+1) = L_k + D L_k.  The point is regular
   if and only if L_n = L_(n-1) (saturation criterion: Gerard and Levelt, Ann. Inst. Fourier 23
   (1973) 157, Theoremes 4.1 and 4.2 with l = 1).  The quotients L_k / O^n are finite modules
   over Q[t]/f^m, so nothing is truncated.
3. Certificate.  If the sequence stops, a basis T of the last lattice is a rational matrix
   for which J = T I has at most a simple pole.  This is checked separately in Q(t), from
   f (T' + T B) T^(-1) alone.  A verdict "regular" with a checked certificate does
   not depend on step 2.  A verdict "irregular" uses step 2; for small blocks it can be
   compared with Fuchs's criterion for a cyclic vector (`cross_check`).
   If the time limit is reached while the certificate is checked, the verdict "regular"
   stays and `certified` is None.

Infinity is treated in u = 1/t.  The roots of one irreducible factor are conjugate and share
the verdict.

    records = regularity(de)                    # all singular points, infinity included
    records = regularity(de, points=["inf"])    # or SingularPoint objects
"""
from __future__ import annotations

import random
import time

from flint import fmpq, fmpq_poly

from .de import LineDE, SingularPoint
from .expr import Rat

__all__ = ["regularity", "describe", "check_points", "line_entries", "IrregularPoint", "TIME_LIMIT"]

TIME_LIMIT = 900.0          # seconds per block and point in a run; None: no limit

_ONE, _X = fmpq_poly([1]), fmpq_poly([0, 1])


class IrregularPoint(ValueError):
    """A condition was requested at an irregular singular point."""


class _TimeLimit(Exception):
    pass


class _NoCyclicVector(ArithmeticError):
    pass


class _Clock:
    def __init__(self, limit):
        self.end = None if limit is None else time.time() + limit

    def check(self):
        if self.end is not None and time.time() > self.end:
            raise _TimeLimit


# ------------------------------------------------------------------ arithmetic modulo f^m
def _valuation(p: fmpq_poly, f: fmpq_poly, cap: int) -> int:
    """min(valuation of p at f, cap)."""
    if p == 0:
        return cap
    v = 0
    while v < cap:
        q, r = divmod(p, f)
        if r != 0:
            break
        p, v = q, v + 1
    return v


def _inverse(a: fmpq_poly, M: fmpq_poly) -> fmpq_poly:
    g, s, _ = a.xgcd(M)
    if g.degree() != 0:
        raise ArithmeticError("not a unit")
    return (s / g[0]) % M


def _monic(f: fmpq_poly) -> fmpq_poly:
    return f / f.leading_coefficient()


# --------------------------------------------------------------------------------- blocks
def _components(n: int, adj) -> list:
    """Strongly connected components (Tarjan, without recursion)."""
    index, low, on, stack, out, count = {}, {}, set(), [], [], 0
    for root in range(n):
        if root in index:
            continue
        index[root] = low[root] = count
        count += 1
        stack.append(root)
        on.add(root)
        work = [(root, iter(adj[root]))]
        while work:
            v, it = work[-1]
            for w in it:
                if w not in index:
                    index[w] = low[w] = count
                    count += 1
                    stack.append(w)
                    on.add(w)
                    work.append((w, iter(adj[w])))
                    break
                if w in on:
                    low[v] = min(low[v], index[w])
            else:
                work.pop()
                if work:
                    low[work[-1][0]] = min(low[work[-1][0]], low[v])
                if low[v] == index[v]:
                    comp = []
                    while True:
                        w = stack.pop()
                        on.discard(w)
                        comp.append(w)
                        if w == v:
                            break
                    out.append(sorted(comp))
    return out


def line_entries(de: LineDE) -> dict:
    """{(i, j): (numerator, denominator)} of the non-zero entries of A = P/q, reduced."""
    coeffs: dict = {}
    for k, Pk in enumerate(de.P):
        for i, row in enumerate(Pk):
            for j, c in enumerate(row):
                if c != 0:
                    coeffs.setdefault((i, j), {})[k] = c
    zero, out = fmpq(0), {}
    for key, d in coeffs.items():
        e = Rat(fmpq_poly([d.get(k, zero) for k in range(max(d) + 1)]), de.q)
        out[key] = (e.num, e.den)
    return out


def _at_infinity(B: dict) -> dict:
    """Entries of -A(1/u)/u^2 as reduced (numerator, denominator) in u = 1/t."""
    out = {}
    for key, (a, b) in B.items():
        e = a.degree() - b.degree() + 2
        ra, rb = fmpq_poly(list(reversed(a.coeffs()))), fmpq_poly(list(reversed(b.coeffs())))
        out[key] = (-ra * _X ** max(0, -e), rb * _X ** max(0, e))   # ra(0), rb(0) != 0: no common factor u
    return out


# --------------------------------------------------------------------- lattice saturation
def _echelon(rows, f, m, clock):
    """(basis, length) of the module generated by the rows in (Q[t]/f^m)^n.  Pivots are
    entries of minimal valuation; the pivot entry of a basis row is a power of f."""
    M = f ** m
    rows = [r for r in rows if any(x != 0 for x in r)]
    basis, length = [], 0
    while rows:
        clock.check()
        best = None
        for i, r in enumerate(rows):
            for j, x in enumerate(r):
                if x != 0:
                    v = _valuation(x, f, m)
                    if best is None or v < best[0]:
                        best = (v, i, j)
                    if v == 0:
                        break
            if best and best[0] == 0:
                break
        if best is None:
            break
        v, i, j = best
        pivot = rows.pop(i)
        fv = f ** v
        unit = _inverse(pivot[j] // fv, M)
        pivot = [(x * unit) % M for x in pivot]             # the pivot entry is f^v (mod f^m)
        left = []
        for r in rows:
            if r[j] != 0:
                c = r[j] // fv                              # exact, since v is minimal
                r = [(a - c * b) % M for a, b in zip(r, pivot)]
            if any(x != 0 for x in r):
                left.append(r)
        rows = left
        basis.append(pivot)
        length += m - v
    return basis, length


def _saturate(B: dict, n: int, f: fmpq_poly, clock):
    """B: {(i, j): (numerator, denominator)}, reduced.  Returns (pole order r, regular,
    number of steps, lattice).  lattice = (G, m) with L = O^n + <G/f^m> stable under D, if
    the point is regular and r > 1; otherwise None."""
    parts, r = {}, 0
    for key, (a, b) in B.items():
        o = 0
        while True:
            q, rem = divmod(b, f)
            if rem != 0:
                break
            b, o = q, o + 1
        parts[key] = (a, b, o)
        r = max(r, o)
    if r <= 1:
        return r, True, 0, None
    df, fr = f.derivative(), f ** (r - 1)

    def matrix_mod(K):                                      # f^r B modulo f^K
        M = f ** K
        C = [[fmpq_poly([0])] * n for _ in range(n)]
        cache = {}
        for (i, j), (a, b, o) in parts.items():
            key = str(b)
            if key not in cache:
                cache[key] = _inverse(b % M, M)
            C[i][j] = (a * f ** (r - o) * cache[key]) % M
        return C

    m = r - 1
    G, length = _echelon(matrix_mod(m), f, m, clock)        # L_1
    if length == 0:
        return r, True, 0, None
    k = 1
    while k < n:                                            # L_k is known; compute L_(k+1)
        clock.check()
        m2 = m + r - 1
        M, C = f ** m2, matrix_mod(m2)
        new = [[(x * fr) % M for x in g] for g in G]
        for g in G:
            used = [i for i in range(n) if g[i] != 0]
            row = []
            for j in range(n):
                s = fr * (f * g[j].derivative() - m * df * g[j])
                for i in used:
                    if C[i][j] != 0:
                        s += g[i] * C[i][j]
                row.append(s % M)
            new.append(row)
        G0, m0 = G, m
        G, length2 = _echelon(new, f, m2, clock)
        if length2 == length:                               # stationary: L_k is stable under D
            return r, True, k, (G0, m0)
        if length2 < length:
            raise ArithmeticError("the lattices do not increase")
        s = min(_valuation(x, f, m2) for g in G for x in g)  # lower the common pole order
        if s:
            G = [[x // f ** s for x in g] for g in G]
        m, length, k = m2 - s, length2, k + 1
    return r, False, n, None                                # L_n differs from L_(n-1)


# ---------------------------------------------------------------------------- certificate
def _gauge(G, m: int, n: int, f: fmpq_poly):
    """Basis T = N/f^m of the lattice O^n + <G/f^m>: the echelon rows, then unit rows for the
    other columns.  With the columns in the order `pivots`, N is upper triangular."""
    pivots, rows, free = [], [], set(range(n))
    for a, g in enumerate(G):                               # later rows vanish in the pivot column of row a
        v = min(_valuation(x, f, m) for x in g)
        j = next(j for j in sorted(free) if g[j] == f ** v and all(h[j] == 0 for h in G[a + 1:]))
        pivots.append(j)
        free.discard(j)
        rows.append(list(g))
    for j in sorted(free):
        pivots.append(j)
        rows.append([f ** m if i == j else fmpq_poly([0]) for i in range(n)])
    return pivots, rows


def _verify_gauge(B: dict, n: int, f: fmpq_poly, m: int, pivots, rows, clock) -> bool:
    """Check in Q(t) that S = f (T' + T B) T^(-1) has no pole at f for T = rows/f^m, that is,
    that J = T I has at most a simple pole there.  Uses only that the numerator of T is
    triangular with non-zero diagonal; no lattice arithmetic."""
    scale, zero, fr = Rat(_ONE, f ** m), Rat.const(0), Rat(f, _ONE)
    T = [[Rat(x, _ONE) * scale if x != 0 else zero for x in r] for r in rows]
    for a in range(n):
        if T[a][pivots[a]].is_zero() or any(not T[b][pivots[a]].is_zero() for b in range(a + 1, n)):
            return False
    Br = {key: Rat(a, b) for key, (a, b) in B.items()}
    for row in T:
        clock.check()
        R = [x.diff() for x in row]
        for (i, j), b in Br.items():
            if not row[i].is_zero():
                R[j] = R[j] + row[i] * b
        S = []                                              # row of S: solve S T = f R by substitution
        for a in range(n):
            x = R[pivots[a]] * fr
            for b in range(a):
                if not S[b].is_zero() and not T[b][pivots[a]].is_zero():
                    x = x - S[b] * T[b][pivots[a]]
            if not x.is_zero():
                x = x * T[a][pivots[a]].inv()
                if _valuation(x.den, f, 1):
                    return False
            S.append(x)
    return True


# -------------------------------------------------------------------------- cyclic vector
def _cyclic(B: dict, n: int, clock, seed: int = 1) -> list:
    """Coefficients a_1 .. a_n of y^(n) + a_1 y^(n-1) + ... + a_n y = 0 for y = c.I with a
    random row vector c: constant in the first attempts, then with polynomial entries of degree
    below n (a block need not have a constant cyclic vector)."""
    rng = random.Random(seed)
    zero = Rat.const(0)
    Br = {key: Rat(a, b) for key, (a, b) in B.items()}
    for attempt in range(20):
        degree = 0 if attempt < 10 else n - 1
        rows = [[Rat(fmpq_poly([rng.randint(-9, 9) for _ in range(degree + 1)])) for _ in range(n)]]
        for _ in range(n):
            clock.check()
            c = rows[-1]
            new = [x.diff() for x in c]
            for (i, j), b in Br.items():
                if not c[i].is_zero():
                    new[j] = new[j] + c[i] * b
            rows.append(new)
        M = [[rows[k][j] for k in range(n)] + [rows[n][j]] for j in range(n)]    # sum_k z_k rows[k] = rows[n]
        independent = True
        for col in range(n):
            clock.check()
            p = next((i for i in range(col, n) if not M[i][col].is_zero()), None)
            if p is None:
                independent = False
                break
            M[col], M[p] = M[p], M[col]
            inv = M[col][col].inv()
            M[col] = [x * inv for x in M[col]]
            for i in range(n):
                if i != col and not M[i][col].is_zero():
                    c = M[i][col]
                    M[i] = [x - c * y for x, y in zip(M[i], M[col])]
        if independent:
            z = [M[k][n] for k in range(n)]
            return [zero - z[n - i] for i in range(1, n + 1)]
    raise _NoCyclicVector("no cyclic vector found")


def _fuchs(coefficients, f) -> bool:
    """Fuchs's criterion at the irreducible polynomial f, or at infinity for f = None."""
    for i, a in enumerate(coefficients, 1):
        if a.is_zero():
            continue
        if f is None:
            if a.num.degree() - a.den.degree() > -i:
                return False
        elif _valuation(a.den, f, i + 1) > i:
            return False
    return True


# --------------------------------------------------------------------------------- driver
def _key(f) -> str:
    return "inf" if f is None else str(_monic(f))


def _wanted(de: LineDE, singular, points):
    """Monic irreducible factors (None for infinity) of the requested points, without repeats."""
    if points is None:
        factors = [p.factor for p in singular] + [None]
    else:
        factors = []
        for p in points:
            if isinstance(p, SingularPoint):
                factors.append(p.factor)
            elif str(p) == "inf":
                factors.append(None)
            else:
                raise ValueError(f"regularity: {p!r} is neither a SingularPoint nor 'inf'")
    out, seen = [], set()
    for f in factors:
        if _key(f) not in seen:
            seen.add(_key(f))
            out.append(None if f is None else _monic(f))
    return out


def regularity(de: LineDE, points=None, *, time_limit=None, certify: bool = True, cross_check: int = 0,
               certificates: bool = False, entries: dict | None = None) -> list:
    """Test singular points of the line DE.

    points: SingularPoint objects of de.singular_points() or "inf"; default: all singular
    points and infinity.  time_limit: seconds per block and point (None: no limit).
    certify: check the certificate of every regular verdict.  cross_check: largest block size
    for which the verdict is compared with Fuchs's criterion for a cyclic vector (the entry
    `cross_check` of a block is None if no cyclic vector was found).
    certificates: include the gauge matrices in the records.

    One record per irreducible factor of the denominator (and one for infinity):

      points            labels of its roots, or ["inf"]
      factor            the factor as a polynomial in t (None for infinity)
      pole_order        order of the pole of A (at infinity: of the matrix in u = 1/t)
      pole_order_blocks largest order within a diagonal block
      regular           True, False, or None if the time limit was reached
      blocks            one entry for every diagonal block with a pole of order > 1:
                        masters, size, pole_order, regular, steps, certified, seconds
    """
    E = line_entries(de) if entries is None else entries
    n = de.n
    singular = de.singular_points()
    labels: dict = {}
    for p in singular:
        labels.setdefault(_key(p.factor), []).append(p.label())
    adj = [[] for _ in range(n)]
    for i, j in E:
        adj[i].append(j)
    comps = _components(n, adj)
    where = {i: (c, a) for c, comp in enumerate(comps) for a, i in enumerate(comp)}
    blocks = [{} for _ in comps]
    for (i, j), v in E.items():
        if where[i][0] == where[j][0]:
            blocks[where[i][0]][where[i][1], where[j][1]] = v
    at_inf: dict = {}
    orders: dict = {}                                       # {denominator: {factor: multiplicity}}
    for _, b in E.values():
        s = str(b)
        if s not in orders:
            orders[s] = {str(_monic(g)): e for g, e in b.factor()[1]} if b.degree() > 0 else {}

    def order(entries_, f):
        if f is None:
            return max([max(0, a.degree() - b.degree() + 2) for a, b in entries_.values()] or [0])
        return max([orders[str(b)].get(str(f), 0) for _, b in entries_.values()] or [0])

    cyclic: dict = {}
    out = []
    for f in _wanted(de, singular, points):
        start = time.time()
        rec = {"points": ["inf"] if f is None else labels.get(_key(f), [str(f)]),
               "factor": None if f is None else str(f).replace("x", "t"),
               "pole_order": order(E, f), "pole_order_blocks": 0, "regular": True, "blocks": []}
        for c, comp in enumerate(comps):
            o = order(blocks[c], f)
            rec["pole_order_blocks"] = max(rec["pole_order_blocks"], o)
            if o <= 1:
                continue
            if f is None and c not in at_inf:
                at_inf[c] = _at_infinity(blocks[c])
            B, g, nb = (at_inf[c], _X, len(comp)) if f is None else (blocks[c], f, len(comp))
            t0 = time.time()
            b = {"masters": comp, "size": nb, "pole_order": o, "regular": None, "steps": None, "certified": None}
            try:
                r, regular, steps, lattice = _saturate(B, nb, g, _Clock(time_limit))
                if r != o:
                    raise ArithmeticError("pole orders disagree")
                b.update(regular=regular, steps=steps)
                if regular and lattice is not None and (certify or certificates):
                    pivots, rows = _gauge(*lattice, nb, g)
                    if certify:
                        b["certified"] = _verify_gauge(B, nb, g, lattice[1], pivots, rows, _Clock(time_limit))
                        if not b["certified"]:
                            raise ArithmeticError(f"the certificate of a regular point failed ({rec['points'][0]})")
                    if certificates:
                        b["certificate"] = {"variable": "u = 1/t" if f is None else "t", "f": str(g), "m": lattice[1],
                                            "pivots": pivots, "numerator": [[str(x) for x in row] for row in rows]}
            except _TimeLimit:
                pass
            if nb <= cross_check and b["regular"] is not None:
                try:
                    if c not in cyclic:
                        try:
                            cyclic[c] = _cyclic(blocks[c], nb, _Clock(time_limit))
                        except _NoCyclicVector:
                            cyclic[c] = None
                    if cyclic[c] is None:
                        b["cross_check"] = None                 # not made: no cyclic vector found
                    else:
                        b["cross_check"] = _fuchs(cyclic[c], f)
                        if b["cross_check"] != b["regular"]:
                            raise ArithmeticError(f"saturation and Fuchs's criterion disagree ({rec['points'][0]})")
                except _TimeLimit:
                    pass
            b["seconds"] = round(time.time() - t0, 2)
            rec["blocks"].append(b)
            if b["regular"] is False:
                rec["regular"] = False
            elif b["regular"] is None and rec["regular"]:
                rec["regular"] = None
        rec["seconds"] = round(time.time() - start, 2)
        out.append(rec)
    return out


def describe(rec: dict) -> str:
    """One line for a record of `regularity`."""
    where = rec["points"][0] if len(rec["points"]) == 1 else f"{len(rec['points'])} roots of {rec['factor']}"
    verdict = {True: "regular", False: "irregular", None: "undecided (time limit)"}[rec["regular"]]
    if rec["pole_order_blocks"] <= 1:
        how = "simple pole" if rec["pole_order"] == 1 else "simple poles in the diagonal blocks"
    else:
        tested = rec["blocks"]
        how = f"{len(tested)} block{'s' if len(tested) != 1 else ''} tested, largest size {max(b['size'] for b in tested)}"
        if rec["regular"] and all(b["certified"] for b in tested):
            how += ", certified"
    return f"t = {where}: pole order {rec['pole_order']}, {verdict} ({how})"


def check_points(lines, tasks, time_limit=TIME_LIMIT) -> dict:
    """Regularity of the points of a run.  lines: [(line entry, LineDE)]; tasks: PointTask.
    Returns {task index: {"matrix_pole_order", "regular"}}.  A condition at an irregular point
    raises IrregularPoint."""
    out = {}
    for k, (_, de) in enumerate(lines):
        mine = [t for t in tasks if t.line_index == k]
        if not mine:
            continue
        singular = de.singular_points()
        chosen = {}
        for t in mine:
            if t.target == "inf":
                chosen[t.index] = "inf"
            else:
                chosen[t.index] = min(singular, key=lambda p: abs(p.value - t.target))
        records = {}
        for rec in regularity(de, list(chosen.values()), time_limit=time_limit):
            records["inf" if rec["factor"] is None else rec["factor"]] = rec
        for t in mine:
            p = chosen[t.index]
            rec = records["inf" if p == "inf" else str(_monic(p.factor)).replace("x", "t")]
            if rec["regular"] is False and t.conditions:
                raise IrregularPoint(
                    f"{t.label}: irregular singular point of the differential equation (pole order "
                    f"{rec['pole_order']}); the conditions hold at regular singular points only")
            out[t.index] = {"matrix_pole_order": rec["pole_order"], "regular": rec["regular"]}
    return out
