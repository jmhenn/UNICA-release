"""Which conditions a singular point can give, from the equation alone (option `exact`).

At a regular singular point the number of conditions follows from the local solutions, and these follow from
finitely many coefficients of the equation there.  Nothing is transported and no loop is computed.  With u = t - t_k
(u = 1/t at infinity) and dI/dt = A I:

1. Shear.  W_i = u^(s_i) I_i with integers s_i >= s_j + P_ij - 1, P_ij the pole order of A_ij, obeys
   u dW/du = (R + B_1 u + B_2 u^2 + ...) W: a simple pole.  The smallest such s is found by iteration; if there is
   none (a diagonal block with a pole of higher order that a shear cannot remove) the point is `undecided`.
2. Classes.  The eigenvalues of R, block by block of the block-triangular form, are the exponents b + f + a eps of
   the solutions.  The loop matrix has the eigenvalues exp(2 pi i (f + a eps)) with the same multiplicities.
3. Logarithms and poles.  For a class with exponents nu + m, m integer, the solutions u^nu sum_m W_m u^m without
   logarithm are counted order by order from (nu + m - R) W_m = sum_(k > 0) B_k W_(m - k): the matrix is singular
   only at the exponents of the class.  For the class a = 0, f = 0 the solutions with I = u^(-s) W free of poles are
   a subspace given by finitely many linear equations.

The number of conditions of a point is therefore known exactly, not only bounded:
   forbidden class: its multiplicity;  no logarithm: multiplicity - (solutions without logarithm);
   no pole: (solutions without logarithm) - (analytic solutions).
A point with the number zero cannot contribute, and is left out.

Arithmetic.  The coefficients are rational numbers, or elements of the number field of the singular point.  They are
reduced modulo a prime of 62 bits for which the point is a root of its minimal polynomial.  Ranks and multiplicities
modulo a prime differ from the exact ones only if the prime divides one of finitely many numbers.  The primes do not
depend on the problem; for one of them the probability is of order (number of tests) / 2^61, below 10^-12 for
all systems considered.  In this sense the numbers are exact; an unlucky prime could only change the number of
conditions found, not make a wrong condition, and the census compares its ranks with these numbers.

If step 1 fails, the blocks with a pole of higher order are first brought to a simple pole by an exact rational change of
basis J = T I (lattice saturation, unica.regularity); T is polynomial in 1/f, its inverse polynomial, f the factor of
the point.  J has the same classes and logarithms; the analytic solutions are counted for I = T^(-1) J.

Not covered (`undecided`, the point is computed with the loop matrix): no such T (irregular point, or infinity), exponents outside
the window of classes, masters that are normalised with a root at the point."""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
from flint import fmpq, fmpq_poly, fmpz, nmod_mat, nmod_poly

from .conditions import resolve
from .de import line_de_from_rat
from .expr import Rat
from .regularity import _Clock, _components, _gauge, _monic, _saturate, _TimeLimit, line_entries
from .speed import options

__all__ = ["LocalStructure", "LocalAnalysis"]

GAUGE_TIME = 60.0          # seconds for the change of basis of a block
MAX_EXPONENT = 60           # |b| of the integer parts that are recognised
ALIAS_FACTOR = 3            # labels with amax < |a| <= ALIAS_FACTOR * amax are looked at: equal to a label of the window?


class _BadPrime(ArithmeticError):
    pass


@dataclass
class LocalStructure:
    """The solutions near one singular point."""
    decided: bool
    why: str = ""                                   # reason if not decided
    classes: dict = field(default_factory=dict)     # {(a, f): multiplicity}
    integers: dict = field(default_factory=dict)    # {(a, f): sorted integer parts b (shear frame) with multiplicity}
    nolog: dict = field(default_factory=dict)       # {(a, f): solutions without logarithm}
    analytic: int = 0                               # solutions of the class (0, 0) that are power series
    pole_order: int = 0                             # largest pole of a solution of the class (0, 0) without logarithm
    shear: list = field(default_factory=list)       # s_i
    matrix_pole: int = 0
    prime: int = 0
    seconds: float = 0.0
    data: object = field(default=None, repr=False)  # LocalData for unica.local

    def ranks(self, conditions) -> list | None:
        """Number of independent conditions for each entry of a "conditions" list; None if undecided."""
        if not self.decided:
            return None
        out, zero = [], (0, Fraction(0))
        for c in map(resolve, conditions):
            r = 0
            for (a, f), m in self.classes.items():
                if c.forbid(a, f):
                    r += m
                elif c.nolog(a, f):
                    r += m - self.nolog[a, f]
            if c.nopole and zero in self.classes and not c.forbid(*zero):
                r += self.nolog[zero] - self.analytic
            out.append(r)
        return out

    def forbidden(self, conditions) -> dict:
        """{class or kind of solution: number of conditions} for all entries of a "conditions" list."""
        out, zero = {}, (0, Fraction(0))
        for c in map(resolve, conditions):
            for (a, f), m in sorted(self.classes.items(), key=lambda x: (x[0][1], x[0][0])):
                if c.forbid(a, f):
                    out[f"(a={a},f={f})"] = m
                elif c.nolog(a, f) and m > self.nolog[a, f]:
                    out[f"logarithms in (a={a},f={f})"] = m - self.nolog[a, f]
            if c.nopole and zero in self.classes and not c.forbid(*zero) and self.nolog[zero] > self.analytic:
                out["poles"] = self.nolog[zero] - self.analytic
        return out

    def table(self) -> list:
        """As Census.table; logs: 0, 1 (the nilpotent part has rank 1), or "yes" (the power is not determined here)."""
        return [{"a": a if isinstance(a, int) else str(a), "f": str(f), "mult": m, "logs": {0: 0, 1: 1}.get(m - self.nolog[a, f], "yes")}
                for (a, f), m in sorted(self.classes.items(), key=lambda x: (x[0][1], x[0][0]))]


@dataclass
class LocalData:
    """What unica.local needs of the analysis."""
    analysis: "LocalAnalysis"           # of the equation in the frame that is used
    point: object                       # SingularPoint of that equation, or "inf"
    red: "_Reduced"
    r: int | None                       # the point modulo red.p
    e: int                              # order of the zero of q
    s: np.ndarray                       # shear with s_i >= s_j for every A_ij != 0
    ints: dict                          # {class: integer parts of its exponents}
    reach: int                          # orders of the class (0, 0) that decide whether a solution is analytic
    diagonal: list                      # exact diagonal elements of R, None if not recognised
    eps: Fraction

    @property
    def gauge(self):
        return self.analysis.gauge

    @property
    def frame(self):
        return self.analysis.frame


class _Reduced:
    """The equation P/q modulo a prime p."""

    def __init__(self, entries: dict, q: fmpq_poly, p: int):
        self.p, self.keys = p, list(entries)
        self.deg = max((x.degree() for x in entries.values()), default=0)
        w, rows = self.deg + 1, []
        for x in entries.values():
            c = self._mod(x)
            rows += c + [0] * (w - len(c))
        self.C = nmod_mat(len(self.keys), w, rows, p)
        self.q = nmod_poly(self._mod(q), p)

    def _mod(self, x: fmpq_poly) -> list:
        d = int(x.denom()) % self.p
        if d == 0:
            raise _BadPrime
        inv, p = pow(d, -1, self.p), self.p
        return [int(c) * inv % p for c in x.numer().coeffs()]

    def at(self, r: int | None, e: int, K: int):
        """Coefficients of A(t_k + u) at u^(-e) ... u^(K - 1 - e) for all entries; at infinity (r None) those of
        -A(1/u)/u^2."""
        p, w = self.p, self.deg + 1
        if r is None:
            # P(1/u) = u^-deg sum_k P_(deg - k) u^k, q(1/u) = u^-dq qr(u)
            T = [[1 if a + b == self.deg else 0 for b in range(K)] for a in range(w)]
            q = self.q.reverse()
            g, sign = q, -1
        else:
            x = nmod_poly([r, 1], p)
            T, y = [], nmod_poly([1], p)
            for _ in range(w):
                c = [int(v) for v in y.coeffs()][:K]
                T.append(c + [0] * (K - len(c)))
                y = y * x
            q = self.q(x)
            c = [int(v) for v in q.coeffs()]
            if any(c[:e]) or not c[e]:
                raise _BadPrime
            g, sign = nmod_poly(c[e:], p), 1
        gi = [int(v) for v in g.inverse_series_trunc(K).coeffs()]
        gi += [0] * (K - len(gi))
        G = [[sign * gi[b - a] % p if b >= a else 0 for b in range(K)] for a in range(K)]
        M = self.C * (nmod_mat(w, K, [v for t in T for v in t], p) * nmod_mat(K, K, [v for t in G for v in t], p))
        return np.array([int(v) for v in M.entries()], dtype=object).reshape(len(self.keys), K)


def shear(P: np.ndarray) -> np.ndarray | None:
    """The smallest integers s_i >= 0 with s_i >= s_j + P_ij - 1 (P_ij = -1000: no entry); None if there are none."""
    n = P.shape[0]
    s = np.zeros(n, int)
    for _ in range(n + 1):
        new = np.maximum(s, (s[None, :] + P - 1).max(axis=1))
        if (new == s).all():
            return s
        s = new
    return None


def _product(A: dict, B: dict) -> dict:
    byrow, out = {}, {}
    for (k, j), v in B.items():
        byrow.setdefault(k, []).append((j, v))
    for (i, k), a in A.items():
        for j, b in byrow.get(k, ()):
            out[i, j] = out[i, j] + a * b if (i, j) in out else a * b
    return {key: v for key, v in out.items() if not v.is_zero()}


def _inverse_triangular(t, pivots) -> list:
    """Inverse of a matrix that is upper triangular with its columns in the order `pivots`."""
    n, zero = len(t), Rat.const(0)
    inv = [[zero] * n for _ in range(n)]                    # x = t^(-1) e_c: solve from the last row
    for c in range(n):
        x = [zero] * n
        for a in range(n - 1, -1, -1):
            v = Rat.const(1) if a == c else zero
            for b in range(a + 1, n):
                if not t[a][pivots[b]].is_zero() and not x[b].is_zero():
                    v = v - t[a][pivots[b]] * x[b]
            x[a] = v * t[a][pivots[a]].inv() if not v.is_zero() else zero
        for a in range(n):
            inv[pivots[a]][c] = x[a]
    return inv


STRUCTURAL = ("pole of higher order in a diagonal block", "no suitable prime")     # undecided, but not because of a label


def _show(classes: dict) -> str:
    return "{" + ", ".join(f"(a = {a}, f = {f}) x {m}" for (a, f), m in classes.items()) + "}"


class LocalAnalysis:
    """The local structure at the singular points of one line DE.

    How an exponent x (an exact number) gets its label (b, a, f), x = b + f + a eps.  At one value of eps the label is
    not unique: (a - a') eps + f - f' can be an integer.  Two measures make a wrong label impossible within the stated limits.

    1. Two values of eps (option `labels`, the default).  If the equation has eps as a symbol, de.meta["_generic"] =
       (eps', the equation at eps'), eps' = -1/1000003.  At eps' no two labels with |a| <= 3 amax are equal, so the classes
       {(a, f): multiplicity} at eps' are unique.  At the eps of the run only these classes are looked for, and the point is
       decided only if every exponent is b + f + a eps for one of them and the multiplicities (and, in the same frame, the
       integers b) are those found at eps'.  This is a test, at two values, that the exponents are linear in eps.  Two
       classes of the point that coincide modulo integers at the eps of the run are a true resonance: `undecided`.
    2. One value of eps (no symbol eps in the equation, or labels=0).  The table of labels records every exponent that has
       two labels with |a| <= 3 amax (`_clash`).  A point with such an exponent is `undecided`.  A class with
       |a| > 3 amax that is equal to a label of the window is not noticed in this case.

    `undecided` sends the point to the loop matrix.  Its census works at the one eps of the run, so with a second eps it
    is held to the same test (`confirmed_classes`, unica.points): the classes of the census must be those read at the
    second eps, and a point whose classes could not be read there for a reason of labels (no label in the window, edge
    of the window, resonance, not b + f + a eps) is an error, not a census.  Without a second eps the census refuses an
    eps with coinciding candidates; an exponent outside the lattice of the window, or with |a| > 3 amax, that is equal
    to a label at this eps cannot be noticed by any means at one eps.
    labels: {point: {(a, f): multiplicity}} known classes (used for a changed basis, and for infinity)."""

    def __init__(self, de, eps: Fraction, amax: int, dmax: int, adenom: int, labels: dict | None = None):
        self._labels, self._companion, self._clash, self._integers = dict(labels or {}), None, {}, {}
        self.de, self.n, self.eps, self.window = de, de.n, Fraction(eps), (amax, dmax, adenom)
        n, zero = self.n, None
        coeffs: dict = {}
        for k, Pk in enumerate(de.P):
            for i, row in enumerate(Pk):
                for j, c in enumerate(row):
                    if c:
                        coeffs.setdefault((i, j), {})[k] = c
        self.entries = {key: fmpq_poly([d.get(k, 0) for k in range(max(d) + 1)]) for key, d in coeffs.items()}
        self.blocks = _components(n, [[j for j in range(n) if (i, j) in self.entries] for i in range(n)])
        self._random = random.Random(20261227)
        self._reduced, self._bad, self._tables, self._found = [], set(), {}, {}
        self.gauge = self.frame = None      # {(i, j): Rat} of T and {(i, j): polynomial} of its inverse, if the equation is that of T I

    # ----------------------------------------------------------------- primes
    def _with_root(self, factor):
        """A reduction of the equation for which the factor has a root: (reduction, root)."""
        def root(p):
            try:
                c = [int(x.p) * pow(int(x.q) % p, -1, p) % p for x in factor.coeffs()]
            except ValueError:
                return None
            f = nmod_poly(c, p)
            if f.degree() != factor.degree():
                return None
            if f.degree() == 1:
                return -c[0] * pow(c[1], -1, p) % p
            # the roots of f are those of gcd(x^p - x, f)
            x = nmod_poly([0, 1], p)
            g = (x.pow_mod(p, f) - x).gcd(f)
            if g.degree() < 1:
                return None
            r = [h for h, _ in g.factor()[1] if h.degree() == 1]
            return min(int(-h[0] / h[1]) for h in r) if r else None
        for red in self._reduced:
            if red.p not in self._bad:
                r = root(red.p) if factor is not None else 0
                if r is not None:
                    return red, (r if factor is not None else None)
        for _ in range(2000):
            p = self._random.randrange(2 ** 61, 2 ** 62) | 1
            if not fmpz(p).is_probable_prime() or p in self._bad:
                continue
            r = root(p) if factor is not None else 0
            if r is None:
                continue
            try:
                self._reduced.append(_Reduced(self.entries, self.de.q, p))
            except _BadPrime:
                self._bad.add(p)
                continue
            return self._reduced[-1], (r if factor is not None else None)
        raise ArithmeticError("no prime found")

    def confirmed_classes(self, target):
        """For the loop matrix: ({class: multiplicity} at the singular point nearest to `target` (or "inf") as read at the
        second eps, reason).  (None, "") if there is no second eps, or if the analysis there stopped for a reason that has
        nothing to do with labels (STRUCTURAL): then the census at the one eps is all there is.  (None, reason): the classes
        cannot be confirmed, and the census must not label the point."""
        if not options.labels or self.de.meta.get("_generic") is None:
            return None, ""
        if isinstance(target, str):
            point, key = "inf", "inf"
        else:
            point = min(self.de.singular_points(), key=lambda q: abs(q.value - target))
            key = str(point.factor)
        labels, why = self._classes_at(point, key)
        if labels is None and any(x in why for x in STRUCTURAL):
            return None, ""
        return labels, why

    def _classes_at(self, point, key: str):
        """({class: multiplicity} at the point from the second eps, or None if there is none; reason why the point cannot be
        decided)."""
        if key in self._labels:
            return self._labels[key], ""
        generic, found = self.de.meta.get("_generic") if options.labels else None, None
        if generic is None:
            return None, ""                                 # one eps only: the table with its clashes decides
        eps, de = generic
        if self._companion is None:
            self._companion = LocalAnalysis(de, eps, *self.window)
        if key == "inf":
            found = self._companion.at("inf")
        else:
            same = [q for q in de.singular_points() if _monic(q.factor) == _monic(point.factor)]
            found = self._companion.at(same[0]) if same else None
        if found is None:
            return None, f"not a singular point of the equation at the second eps = {eps}"
        if not found.decided:
            return None, f"at the second eps = {eps}: {found.why}"
        labels = dict(sorted(found.classes.items(), key=lambda c: (c[0][1], c[0][0])))
        seen = {}
        for a, f in labels:
            x = (Fraction(f) + Fraction(a) * self.eps) % 1
            if x in seen:
                return None, (f"resonance: the classes (a = {seen[x][0]}, f = {seen[x][1]}) and (a = {a}, f = {f}) of this point "
                              f"coincide at eps = {self.eps}; choose another eps")
            seen[x] = (a, f)
        self._labels[key], self._integers[key] = labels, (found.shear, found.integers, found.data is not None)
        return labels, ""

    def _table(self, p: int, labels=None) -> dict:
        """{exponent modulo p: (b, a, f)} for the window of classes, or for the given ones."""
        if labels is not None:
            e, out = self.eps.numerator * pow(self.eps.denominator, -1, p) % p, {}
            for a, f in labels:
                q = Fraction(a)
                x = f.numerator * pow(f.denominator, -1, p) + q.numerator * pow(q.denominator, -1, p) * e
                for b in range(-MAX_EXPONENT, MAX_EXPONENT + 1):
                    out[(x + b) % p] = (b, a, f)
            return out
        if p not in self._tables:
            amax, dmax, adenom = self.window
            e = self.eps.numerator * pow(self.eps.denominator, -1, p) % p
            out, clash, step = {}, {}, pow(adenom, -1, p) * e % p
            fractions = sorted({Fraction(j, d) for d in range(1, dmax + 1) for j in range(d)})

            def labels(inside: bool):
                for f in fractions:
                    fp = f.numerator * pow(f.denominator, -1, p) % p
                    for k in range(-ALIAS_FACTOR * amax * adenom, ALIAS_FACTOR * amax * adenom + 1):
                        if (abs(k) <= amax * adenom) == inside:
                            yield (fp + k * step) % p, (k // adenom if k % adenom == 0 else Fraction(k, adenom)), f
            for x, a, f in labels(True):
                for b in range(-MAX_EXPONENT, MAX_EXPONENT + 1):
                    key = (x + b) % p
                    if key in out:                          # equal numbers have equal residues: every clash is seen
                        clash.setdefault(key, (out[key][1:], (a, f)))
                    else:
                        out[key] = (b, a, f)
            for x, a, f in labels(False):                   # labels outside the window that are equal to one inside
                for b in range(-MAX_EXPONENT, MAX_EXPONENT + 1):
                    key = (x + b) % p
                    if key in out:
                        clash.setdefault(key, (out[key][1:], (a, f)))
            self._tables[p], self._clash[p] = out, clash
        return self._tables[p]

    # --------------------------------------------------------------- one point
    def at(self, point) -> LocalStructure:
        """point: SingularPoint of the line, or "inf"."""
        key = "inf" if isinstance(point, str) else str(point.factor)       # conjugate roots share the answer
        if key not in self._found:
            start = time.time()
            labels, why = self._classes_at(point, key)
            if why:
                self._found[key] = LocalStructure(False, why)
                return self._found[key]
            for _ in range(5):
                red, r = self._with_root(None if key == "inf" else point.factor)
                try:
                    found = self._analyse(red, r, 0 if r is None else point.order, point, labels)
                    break
                except _BadPrime:
                    self._bad.add(red.p)
            else:
                found = LocalStructure(False, "no suitable prime")
            direct = True
            if found.data is None and key != "inf" and self.gauge is None:
                other = self._in_other_basis(point)
                if other is not None and other.data is not None:
                    found, direct = other, False
            if labels is not None and found.decided:
                found = self._same_as_expected(found, labels, key, direct)
            found.seconds = time.time() - start
            self._found[key] = found
        return self._found[key]

    def _same_as_expected(self, found: LocalStructure, labels: dict, key: str, direct: bool) -> LocalStructure:
        """found, or `undecided` if the classes are not those of the second eps with the same multiplicities (and integers)."""
        why = ""
        if found.classes != labels:
            why = f"classes {_show(found.classes)} at eps = {self.eps}, but {_show(labels)} at the second eps"
        elif key in self._integers:
            shear, integers, whole = self._integers[key]
            if direct and whole == (found.data is not None) and shear == found.shear and integers != found.integers:
                why = f"the integer parts of the exponents differ: {found.integers} at eps = {self.eps}, {integers} at the second eps"
        if not why:
            return found
        return LocalStructure(False, "the exponents are not b + f + a eps with the same a, b, f at both values of eps: " + why,
                              matrix_pole=found.matrix_pole, prime=found.prime)

    def _in_other_basis(self, point) -> LocalStructure | None:
        """The structure from the equation of J = T I with a simple pole in every diagonal block."""
        f, E, one = _monic(point.factor), line_entries(self.de), Rat(fmpq_poly([1]))
        T, Ti = {(i, i): one for i in range(self.n)}, {(i, i): one for i in range(self.n)}
        try:
            for b in self.blocks:
                B = {(x, y): E[i, j] for x, i in enumerate(b) for y, j in enumerate(b) if (i, j) in E}
                order, regular, _, lattice = _saturate(B, len(b), f, _Clock(GAUGE_TIME))
                if order <= 1:
                    continue
                if not regular or lattice is None:
                    return None
                G, m = lattice
                pivots, rows = _gauge(G, m, len(b), f)
                scale = Rat(fmpq_poly([1]), f ** m)
                t = [[Rat(x) * scale for x in row] for row in rows]
                inv = _inverse_triangular(t, pivots)
                for x, i in enumerate(b):
                    for y, j in enumerate(b):
                        for M, v in ((T, t[x][y]), (Ti, inv[x][y])):
                            M.pop((i, j), None)
                            if not v.is_zero():
                                M[i, j] = v
        except _TimeLimit:
            return None
        if any(v.den.degree() for v in Ti.values()):
            return None
        A = {key: Rat(*v) for key, v in E.items()}
        X = _product(T, A)                                      # T' + T A
        for key, v in T.items():
            d = v.diff()
            if not d.is_zero():
                X[key] = X[key] + d if key in X else d
        X, zero = _product(X, Ti), fmpq(0)
        de = line_de_from_rat([[X.get((i, j), zero) for j in range(self.n)] for i in range(self.n)])
        new = LocalAnalysis(de, self.eps, *self.window, labels={k: v for q in de.singular_points() if _monic(q.factor) == f
                                                              for k, v in ((str(q.factor), self._labels.get(str(point.factor))),) if v})
        new.gauge, new.frame = T, {key: v.num / v.den[0] for key, v in Ti.items()}
        p = [q for q in de.singular_points() if q.factor == point.factor or _monic(q.factor) == f]
        p = min(p, key=lambda q: abs(q.value - point.value), default=None)
        return None if p is None else new.at(p)

    def _analyse(self, red: _Reduced, r, e: int, point=None, labels=None) -> LocalStructure:
        n, p, keys = self.n, red.p, red.keys
        if r is None:                                       # A_inf = -u^(dq - deg - 2) Prev/qrev
            e = max(0, red.deg + 2 - self.de.q.degree())
            lift = self.de.q.degree() - red.deg - 2 + e     # power of u in front of the series
        else:
            lift = 0
        first = red.at(r, e, e + 1)
        P = np.full((n, n), -1000)
        for (i, j), row in zip(keys, first):
            v = next((k for k, x in enumerate(row) if x), e)
            P[i, j] = max(0, e - v - lift)
        s = shear(np.where(P > -1000, np.maximum(P, 1), P))         # with s_i >= s_j, as unica.local needs it
        whole = s is not None and r is not None
        if s is None:
            s = shear(P)
        if s is None:
            return LocalStructure(False, "pole of higher order in a diagonal block (no integer shear)", matrix_pole=int(P.max()), prime=p)
        spread = int(s.max())
        # B_k[i, j] = coefficient of A_ij at u^(k - 1 - s_i + s_j)
        tab, K = self._table(p, labels), e + spread + 2
        A = red.at(r, e, K)
        R = [[0] * n for _ in range(n)]
        for (i, j), row in zip(keys, A):
            k = e - lift - 1 - s[i] + s[j]
            if 0 <= k < K:
                R[i][j] = int(row[k])
        for i in range(n):
            R[i][i] = (R[i][i] + int(s[i])) % p
        classes, ints = {}, {}
        for b in self.blocks:
            chi = nmod_mat(len(b), len(b), [R[i][j] for i in b for j in b], p).charpoly()
            for h, m in chi.factor()[1]:
                root = int(-h[0] / h[1]) if h.degree() == 1 else None
                x = tab.get(root) if root is not None else None
                if x is not None and labels is None and root in self._clash[p]:
                    (a1, f1), (a2, f2) = self._clash[p][root]
                    return LocalStructure(False, f"eps = {self.eps} cannot tell the class (a = {a1}, f = {f1}) from (a = {a2}, f = {f2}): "
                                          "an exponent of this point has both labels.  Use an eps whose denominator has a prime "
                                          "factor above 4 amax adenom (e.g. -1/1009), or give the equation with eps as a symbol",
                                          matrix_pole=int(P.max()), prime=p)
                if x is None:
                    return LocalStructure(False, "an exponent is not in the window of classes" if labels is None else
                                          f"an exponent at eps = {self.eps} is not b + f + a eps for a class (a, f) found at the second eps",
                                          matrix_pole=int(P.max()), prime=p)
                classes[x[1:]] = classes.get(x[1:], 0) + m
                ints.setdefault(x[1:], []).extend([x[0]] * m)
        if labels is None and any(abs(a) == self.window[0] for a, _ in classes):
            # as in the census: with one eps a class at the edge may be another exponent that only looks like it
            return LocalStructure(False, f"occupied class at the edge of the window (|a| = amax = {self.window[0]}); with one value "
                                  "of eps an exponent outside the window may be taken for it", matrix_pole=int(P.max()), prime=p)
        out = LocalStructure(True, classes=classes, integers={c: sorted(v) for c, v in ints.items()}, shear=[int(x) for x in s],
                             matrix_pole=int(P.max()), prime=p)
        zero = (0, Fraction(0))
        ranges = {c: (min(v), max(max(v), spread - 1) if c == zero else max(v)) for c, v in ints.items()}
        orders = max((hi - lo for lo, hi in ranges.values()), default=0)
        if e + spread + orders + 1 > K:
            K = e + spread + orders + 1
            A = red.at(r, e, K)
        Bs = [None]
        for k in range(1, orders + 1):
            M = [0] * (n * n)
            for (i, j), row in zip(keys, A):
                c = e - lift + k - 1 - s[i] + s[j]
                if 0 <= c < K and row[c]:
                    M[i * n + j] = int(row[c])
            Bs.append(nmod_mat(n, n, M, p))
        for c, (lo, hi) in ranges.items():
            nu = (c[1].numerator * pow(c[1].denominator, -1, p) + Fraction(c[0]).numerator * pow(Fraction(c[0]).denominator, -1, p)
                  * self.eps.numerator * pow(self.eps.denominator, -1, p)) % p
            if len(ints[c]) == 1 and c != zero:
                out.nolog[c] = 1                            # a simple class has no logarithm
                continue
            W = self._logfree(R, Bs, nu, lo, hi, set(ints[c]), p)
            out.nolog[c] = d = W[lo].ncols() if W else 0
            if c != zero or not d:
                continue
            if self.frame is not None:
                out.analytic, out.pole_order = self._analytic(W, lo, s, r, d, p)
                continue
            rows, order = [], 0                             # W_(i, m) = 0 for m < s_i
            for m in range(lo, spread):
                w = W[m].tolist()
                for i in range(n):
                    if m < s[i] and any(int(x) for x in w[i]):
                        rows.append(w[i])
                        order = max(order, int(s[i]) - m)
            out.analytic = d - (nmod_mat(len(rows), d, [int(x) for w in rows for x in w], p).rank() if rows else 0)
            out.pole_order = order
        if whole:
            of = lambda x: Fraction(x[0]) + x[2] + Fraction(x[1]) * self.eps
            out.data = LocalData(self, point, red, r, e, s, ints, max(0, spread - ranges[zero][0]) if zero in ranges else 0,
                                 [of(tab[R[i][i]]) if R[i][i] in tab else None for i in range(n)], self.eps)
        return out

    def _analytic(self, W, lo: int, s, r: int, d: int, p: int):
        """(number of combinations of the solutions W for which I = T^(-1) u^(-s) W has no pole, largest pole order)."""
        spread, rows, order = int(s.max()), [], 0
        x = nmod_poly([r, 1], p)
        G = {}
        for key, f in self.frame.items():
            c = [int(v.p) * pow(int(v.q), -1, p) % p for v in f.coeffs()]
            G[key] = [int(v) for v in nmod_poly(c, p)(x).coeffs()]
        w = {m: [[int(v) for v in row] for row in W[m].tolist()] for m in range(lo, spread) if m in W}
        for i in range(self.n):
            for k in range(lo - spread, 0):
                row = [0] * d
                for (a, j), g in G.items():
                    if a == i:
                        for q, c in enumerate(g):
                            y = w.get(k - q + int(s[j]))
                            if c and y is not None:
                                row = [(u + c * v) % p for u, v in zip(row, y[j])]
                if any(row):
                    rows.append(row)
                    order = max(order, -k)
        return d - (nmod_mat(len(rows), d, [v for row in rows for v in row], p).rank() if rows else 0), order

    def _logfree(self, R, Bs, nu: int, lo: int, hi: int, special: set, p: int) -> dict:
        """{m: n x d matrix W_m} for a basis of the solutions u^nu sum_(m >= lo) W_m u^m, up to order hi."""
        n, W = self.n, {}
        for m in range(lo, hi + 1):
            x = (nu + m) % p
            M = nmod_mat(n, n, [((x if i == j else 0) - R[i][j]) % p for i in range(n) for j in range(n)], p)
            rhs = None
            for k in range(1, m - lo + 1):
                t = Bs[k] * W[m - k]
                rhs = t if rhs is None else rhs + t
            if m in special:
                d = rhs.ncols() if rhs is not None else 0
                if d:
                    a, b = M.tolist(), rhs.tolist()
                    M = nmod_mat(n, n + d, [y for u, v in zip(a, b) for y in [int(x) for x in u] + [-int(x) % p for x in v]], p)
                X, k = M.nullspace()
                X = X.tolist()
                N = nmod_mat(n + d, k, [int(X[i][j]) for i in range(n + d) for j in range(k)], p)
                rows = N.tolist()
                sub = lambda q, a, b: nmod_mat(b - a, k, [int(y) for row in q[a:b] for y in row], p)
                W[m] = sub(rows, 0, n)
                if d:
                    C = sub(rows, n, n + d)
                    for j in range(lo, m):
                        W[j] = W[j] * C
                else:
                    for j in range(lo, m):
                        W[j] = nmod_mat(n, k, [0] * (n * k), p)
            else:
                W[m] = M.solve(rhs) if rhs is not None and rhs.ncols() else nmod_mat(n, 0, [], p)
        return W
