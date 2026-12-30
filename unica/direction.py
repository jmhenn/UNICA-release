"""Direction test: which side of the real t axis corresponds to m^2 - i0 on a line.

With the second Symanzik polynomial F(alpha; x) in the convention

    I  ~  int d alpha  U^(...)  (F - i0)^(L D/2 - nu),     F = - sum_I s_I F_I + U sum_j m_j^2 alpha_j,

F is linear in the kinematic variables x, so on a line x = x0 + t d

    F(alpha; x0 + t d) = F(alpha; x0) + t G(alpha),        G = d . grad_x F.

For t -> t + i sigma 0 the polynomial changes by i sigma 0 G.  This is F - i0 for all positive
alpha if sigma G < 0.  Hence

    all coefficients of G <= 0 ("definite -"):  side +1, t -> t + i0;
    all coefficients of G >= 0 ("definite +"):  side -1, t -> t - i0;
    both signs ("indefinite"):                  no side holds for all alpha; the side taken at each
                                                point is a choice, which must be recorded.

The coefficients are tested, not the values of G.  One sign is sufficient for a definite G, not
necessary, so "indefinite" is reported whenever the test does not prove a side; for
"takes_both_signs" = True both signs of G were found at exact positive alpha.

Contracting propagators sets their Feynman parameters to zero, so the coefficients of G of a
subsector are a subset of those of the top sector: a definite top sector covers all its subsectors.

Base point.  The Euclidean region is the set of kinematic points with F > 0 for all positive alpha.
Symanzik.base_region tests a point; base_point_messages words the outcome for the user.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from fractions import Fraction

import flint
import numpy as np
from flint import fmpq, fmpq_poly

from .expr import ExprError, evaluate, parse, symbols, to_fmpq

__all__ = ["Symanzik", "DirectionTest", "symanzik_from_text", "symanzik_from_family",
           "symanzik_from_config", "choose_side", "base_point_test", "base_point_messages", "NOT_TESTED"]

NOT_TESTED = {"status": "not tested", "side": None,
              "note": 'no "F" or "family" in the configuration; the direction of the line was not tested'}


# --------------------------------------------------------------------------- result
@dataclass
class DirectionTest:
    status: str                      # "definite +", "definite -", "indefinite", "constant"
    side: int | None                 # +1: t + i0, -1: t - i0, None: no side for all alpha
    positive: int                    # number of positive / negative coefficients of G (all sectors)
    negative: int
    takes_both_signs: bool | None    # True: shown at exact alpha > 0; None: not decided
    base: str                        # sign of the coefficients of F(x0): positive, negative, mixed, zero
    sectors: list = field(default_factory=list)

    def as_dict(self) -> dict:
        d = {"status": self.status, "side": self.side,
             "coefficients": {"positive": self.positive, "negative": self.negative},
             "F_at_base": self.base, "sectors": self.sectors}
        if self.status == "indefinite":
            d["takes_both_signs"] = self.takes_both_signs
            d["note"] = "the side at each point is a choice and is recorded per point"
        elif self.status == "constant":
            d["note"] = "F does not depend on t on this line"
        return d


def _status(pos: int, neg: int) -> str:
    if pos and neg:
        return "indefinite"
    return "definite +" if pos else "definite -" if neg else "constant"


# ------------------------------------------------------------------------ polynomials
@dataclass
class Symanzik:
    """F (and U if known) with exact coefficients.
    F, U: {exponents of the Feynman parameters: {exponents of the scalars: fmpq}}."""
    alphas: list
    scalars: list                    # kinematic variables and parameters (masses, ...)
    F: dict
    U: dict | None = None
    sectors: list = field(default_factory=list)      # tuples of 0/1, one entry per Feynman parameter

    @property
    def loops(self) -> int:
        return sum(next(iter(self.F))) - 1

    def text(self, which: str = "F") -> str:
        P = getattr(self, which)
        out = []
        for ex, cs in sorted(P.items(), reverse=True):
            c = " + ".join("*".join([f"({v})"] + [f"{n}**{k}" if k > 1 else n for n, k in zip(self.scalars, e) if k])
                           for e, v in sorted(cs.items(), reverse=True))
            out.append("*".join([f"({c})"] + [f"{n}**{k}" if k > 1 else n for n, k in zip(self.alphas, ex) if k]))
        return " + ".join(out)

    def on_line(self, x0: dict, direction: dict, params: dict | None = None) -> tuple[dict, dict]:
        """(F at x0, G) as {alpha exponents: fmpq}; raises if F is not linear in t."""
        used = {k for cs in self.F.values() for e in cs for k, m in enumerate(e) if m}
        val = {}
        for k, n in enumerate(self.scalars):
            if k not in used:
                continue
            if n in x0:
                val[k] = fmpq_poly([to_fmpq(x0[n]), to_fmpq(direction.get(n, 0))])
            elif params and n in params:
                val[k] = fmpq_poly([to_fmpq(params[n])])
            else:
                raise ValueError(f"F depends on {n!r}, which has no value (neither a variable of the line nor a parameter)")
        F0, G = {}, {}
        for ex, cs in self.F.items():
            p = fmpq_poly([0])
            for e, c in cs.items():
                m = fmpq_poly([c])
                for k, r in enumerate(e):
                    if r:
                        m = m * val[k] ** r
                p = p + m
            if p.degree() > 1:
                raise ValueError("F is not linear in t on this line: the direction test needs kinematic variables "
                                 "in which F is linear (invariants and squared masses)")
            if p[0] != 0:
                F0[ex] = p[0]
            if p[1] != 0:
                G[ex] = p[1]
        return F0, G

    def direction(self, line: dict, params: dict | None = None) -> DirectionTest:
        """Direction test on the line {"x0": {...}, "dir": {...}}, combined over the sectors."""
        F0, G = self.on_line(line["x0"], line["dir"], params)
        rows, G_all, F_all = [], {}, {}
        for sec in self.sectors:
            keep = lambda ex: all(k == 0 or on for k, on in zip(ex, sec))
            g = {ex: c for ex, c in G.items() if keep(ex)}
            G_all.update(g)
            F_all.update({ex: c for ex, c in F0.items() if keep(ex)})
            rows.append({"sector": "".join(map(str, sec)),
                         "status": _status(sum(c > 0 for c in g.values()), sum(c < 0 for c in g.values()))})
        pos, neg = sum(c > 0 for c in G_all.values()), sum(c < 0 for c in G_all.values())
        st = _status(pos, neg)
        side = {"definite +": -1, "definite -": 1}.get(st)
        fp, fn = any(c > 0 for c in F_all.values()), any(c < 0 for c in F_all.values())
        base = "mixed" if fp and fn else "positive" if fp else "negative" if fn else "zero"
        both = (_both_signs(G_all) or None) if st == "indefinite" else None
        return DirectionTest(st, side, pos, neg, both, base, rows)


    def base_region(self, x0: dict, params: dict | None = None) -> dict:
        """Is F > 0 for all positive alpha at the point x0?  {"status": ..., ...} with the status

        "Euclidean"      no coefficient of F is negative (sufficient).  Coefficients that vanish at x0 only
                         are counted ("vanishing"): the point can then be on the boundary of the region;
        "not Euclidean"  F vanishes identically at x0, or F < 0 at the exact positive alpha given in "alpha";
        "undecided"      there are negative coefficients, but no negative value of F was found."""
        F0, _ = self.on_line(x0, {}, params)
        n = len(self.alphas)
        used = set()
        for sec in dict.fromkeys(self.sectors):
            on = [k for k in range(n) if sec[k]]
            keep = lambda ex: all(k == 0 or s for k, s in zip(ex, sec))
            terms = {ex: Fraction(int(c.p), int(c.q)) for ex, c in F0.items() if keep(ex)}
            used |= {ex for ex in self.F if keep(ex)}
            at = _negative_value(terms, on, n)
            if at is not None:
                return {"status": "not Euclidean", "F": str(_value(terms, at)),
                        "alpha": {self.alphas[k]: str(at[k]) for k in on},
                        "all_coefficients_negative": all(c < 0 for c in terms.values())}
        signs = [F0[ex] > 0 for ex in used if ex in F0]
        if not signs:
            return {"status": "not Euclidean", "F": "0"}
        if not all(signs):
            return {"status": "undecided", "coefficients": {"positive": sum(signs), "negative": len(signs) - sum(signs)}}
        return {"status": "Euclidean", "vanishing": len(used) - len(signs)}


def _value(terms: dict, alpha) -> Fraction:
    """Exact value of a polynomial {exponents: coefficient}."""
    total = Fraction(0)
    for ex, c in terms.items():
        for a, k in zip(alpha, ex):
            if k:
                c = c * a ** k
        total += c
    return total


def _negative_value(terms: dict, on: list, n: int) -> list | None:
    """Exact alpha, positive for the parameters `on` and zero for the others, with a negative value of the
    homogeneous polynomial; None if none was found.  Floating-point numbers only guide the search: from each
    negative monomial, F/(sum alpha)^degree is lowered on the parameters of this monomial, then on all."""
    negative = sorted((ex for ex, c in terms.items() if c < 0), key=lambda ex: (terms[ex], ex))
    starts = list(dict.fromkeys([tuple(k for k in on if ex[k]) for ex in negative]))[:40]
    if negative:
        starts.append(tuple(on))
    for face in starts:
        part = {ex: c for ex, c in terms.items() if all(k in face for k, e in enumerate(ex) if e)}
        E = np.array([[ex[k] for k in face] for ex in part], dtype=float)
        c = np.array([float(x) for x in part.values()])
        degree = E[0].sum()
        value = lambda y: np.exp(y @ E.T - degree * np.log(np.exp(y).sum(axis=1))[:, None]) @ c     # y = log alpha, one row per point
        y, steps = np.zeros(len(face)), [1.5, 0.5, 0.1, 0.02, 0.004]
        best = value(y[None])[0]
        for _ in range(200):
            if best < 0:
                alpha = _exact_point(part, terms, y, face, on, n)
                if alpha is not None:
                    return alpha
            moves = y + steps[0] * np.concatenate([np.eye(len(face)), -np.eye(len(face))])
            found = value(moves)
            k = int(np.argmin(found))
            if found[k] < best - 1e-15 * abs(best):
                y, best = moves[k], found[k]
            else:
                steps.pop(0)
                if not steps:
                    break
    return None


def _exact_point(part: dict, terms: dict, y, face, on, n: int) -> list | None:
    """Rational alpha near exp(y), positive for all parameters `on`, with an exactly negative value."""
    y = y - y.max()
    for digits in (10, 1000, 10 ** 9):
        alpha = [Fraction(0)] * n
        for k, v in zip(face, y):
            alpha[k] = max(Fraction(float(np.exp(v))).limit_denominator(digits), Fraction(1, digits))
        if _value(part, alpha) >= 0:
            continue
        for power in range(0, 200, 4):                       # the parameters outside the face: small enough
            full = [Fraction(1, 2 ** power) if k in on and k not in face else a for k, a in enumerate(alpha)]
            if _value(terms, full) < 0:
                return full
    return None


def _both_signs(G: dict) -> bool:
    """Look for positive alpha with G > 0 and with G < 0 (exact integers).  Each monomial is
    made large in turn, alpha_e = B^(exponent of alpha_e); this finds every sign carried by a
    monomial that dominates in some corner of the simplex."""
    den = 1
    for c in G.values():
        den *= int(c.q)
    terms = [(ex, int((c * den).p)) for ex, c in G.items()]
    seen = set()
    for (ex, _), B in itertools.product(terms, (1, 7, 1000)):
        v = sum(c * B ** sum(a * b for a, b in zip(ex, e)) for e, c in terms)
        if v:
            seen.add(v > 0)
        if len(seen) == 2:
            return True
    return False


def _split(poly, na: int) -> dict:
    """{alpha exponents: {scalar exponents: coefficient}} of an fmpq_mpoly whose first na
    generators are the Feynman parameters."""
    out = {}
    for ex, c in poly.to_dict().items():
        ex = tuple(int(e) for e in ex)
        out.setdefault(ex[:na], {})[ex[na:]] = fmpq(c) if not isinstance(c, fmpq) else c
    return out


def _poly(text: str, ctx, names, what: str):
    try:
        v = evaluate(parse(str(text)), dict(zip(names, ctx.gens())))
        return ctx.constant(v) if isinstance(v, fmpq) else v
    except ExprError as e:
        raise ValueError(f"{what}: {e}") from None
    except Exception as e:
        raise ValueError(f"{what}: not a polynomial ({e})") from None


def _ctx(names):
    if len(set(names)) != len(names):
        raise ValueError(f"a name is used twice among {names}")
    return flint.fmpq_mpoly_ctx.get(list(names), flint.Ordering.lex)


def _sector(s, n: int) -> tuple:
    """0/1 tuple from "1101", [1, 1, 0, 1] or propagator powers [2, 1, -1, 1] (positive = present)."""
    v = [int(c) for c in s]
    if len(v) != n:
        raise ValueError(f"sector {s!r} has {len(v)} entries, expected {n}")
    if not any(k > 0 for k in v):
        raise ValueError(f"sector {s!r} has no propagator")
    return tuple(int(k > 0) for k in v)


def symanzik_from_text(F: str, scalars, parameters=None, sectors=None, convention: str = "F - i0") -> Symanzik:
    """F as text.  scalars: names of the kinematic variables and parameters; every other symbol
    is a Feynman parameter (or give their list `parameters`, which also fixes the order used by
    `sectors`).  convention: "F - i0" (masses enter as + m^2 alpha U) or "F + i0" (overall sign
    of F reversed)."""
    if convention not in ("F - i0", "F + i0"):
        raise ValueError('convention must be "F - i0" or "F + i0"')
    try:
        syms = symbols(parse(str(F)))
    except ExprError as e:
        raise ValueError(f"F: {e}") from None
    sc = [s for s in scalars if s in syms]
    alphas = list(parameters) if parameters else sorted(syms - set(sc))
    ctx = _ctx(alphas + sc)
    p = _poly(F, ctx, alphas + sc, "F")
    if convention == "F + i0":
        p = -p
    T = _split(p, len(alphas))
    degs = {sum(ex) for ex in T}
    if len(degs) != 1 or min(degs) < 2:
        raise ValueError(f"F must be homogeneous of degree L + 1 in the Feynman parameters {alphas}; "
                         f"degrees found: {sorted(degs)}")
    secs = [_sector(s, len(alphas)) for s in sectors] if sectors else [(1,) * len(alphas)]
    return Symanzik(alphas, sc, T, None, secs)


# ------------------------------------------------------------------------ integral family
def _det(M):
    n = len(M)
    if n == 1:
        return M[0][0]
    acc = None
    for j in range(n):
        if M[0][j].is_zero():
            continue
        x = M[0][j] * _det([r[:j] + r[j + 1:] for r in M[1:]])
        x = -x if j % 2 else x
        acc = x if acc is None else acc + x
    return acc if acc is not None else M[0][0] * 0


def _gram(external, kinematics, ctx_s, scalars):
    """Scalar products p_a . p_b as polynomials in the scalars, from linear rules such as
    {"p1^2": "0", "(p1+p2)^2": "s", "p1*p3": "..."}."""
    pairs = [(i, j) for i in range(len(external)) for j in range(i, len(external))]
    ctx = _ctx(list(external) + ["_"])
    rows, rhs = [], []
    for lhs, r in kinematics.items():
        d = _poly(lhs, ctx, list(external), f"kinematics rule {lhs!r}").to_dict()
        row = [fmpq(0)] * len(pairs)
        for ex, c in d.items():
            idx = [k for k, e in enumerate(ex[:-1]) for _ in range(int(e))]
            if len(idx) != 2:
                raise ValueError(f"kinematics rule {lhs!r}: the left-hand side must be quadratic in {external}")
            row[pairs.index((idx[0], idx[1]))] += c
        rows.append(row)
        rhs.append(_poly(r, ctx_s, scalars, f"kinematics rule {lhs!r}"))
    piv = 0
    for col in range(len(pairs)):
        k = next((i for i in range(piv, len(rows)) if rows[i][col] != 0), None)
        if k is None:
            raise ValueError(f"the kinematics rules do not fix {external[pairs[col][0]]}*{external[pairs[col][1]]}")
        rows[piv], rows[k], rhs[piv], rhs[k] = rows[k], rows[piv], rhs[k], rhs[piv]
        c = rows[piv][col]
        rows[piv], rhs[piv] = [x / c for x in rows[piv]], rhs[piv] * (1 / c)
        for i in range(len(rows)):
            if i != piv and rows[i][col] != 0:
                c = rows[i][col]
                rows[i] = [x - c * y for x, y in zip(rows[i], rows[piv])]
                rhs[i] = rhs[i] - rhs[piv] * c
        piv += 1
    if any(not r.is_zero() for r in rhs[piv:]):
        raise ValueError("the kinematics rules contradict each other")
    G = {}
    for (i, j), r in zip(pairs, rhs):
        G[i, j] = G[j, i] = r
    return G


def symanzik_from_family(loop_momenta, external, propagators, kinematics, scalars, sectors=None,
                         metric: str = "mostly minus") -> Symanzik:
    """U and F of an integral family, computed exactly.

    propagators: text, quadratic in the momenta, either sign: "(k1+p1)^2 - m2" or
        "m2 - (k1+p1)^2".  Momenta multiply as k1*p1.
    external: independent external momenta; kinematics: {"p1^2": "0", "(p1+p2)^2": "s", ...}.
    sectors: list of sectors ("1111", or lists of propagator powers).  Default: the sector with
        all propagators; irreducible numerators should not be part of it.
    metric: "mostly minus" (q^2 = m^2 on shell) or "mostly plus" (q^2 = -m^2).

    With D_e = +-(q_e^2 - m_e^2 + i0) = -+(m_e^2 - q_e^2 - i0) and momenta written for signature
    mostly minus,
        sum_e alpha_e (m_e^2 - q_e^2 - i0) = - k.M.k - 2 k.v - w,
        U = det M,   F = U (v.M^(-1).v - w),   F -> F - i0 U sum_e alpha_e."""
    if metric not in ("mostly minus", "mostly plus"):
        raise ValueError('metric must be "mostly minus" or "mostly plus"')
    ks, ps, n = list(loop_momenta), list(external), len(propagators)
    L = len(ks)
    if not L or not n:
        raise ValueError("a family needs loop momenta and propagators")
    secs = [_sector(s, n) for s in sectors] if sectors else [(1,) * n]
    used = [e for e in range(n) if any(s[e] for s in secs)]
    clash = (set(ks) | set(ps)) & set(scalars)
    if clash:
        raise ValueError(f"{sorted(clash)} are both momenta and scalars")
    alphas = [f"a{e + 1}" for e in range(n)]
    scalars = list(scalars)
    ring = _ctx(alphas + scalars)
    gens = ring.gens()
    lift = lambda c: ring.from_dict({(0,) * n + tuple(e): v for e, v in c.items()})
    ctx_s = _ctx(scalars + ["_"])                       # "_" keeps the ring non-empty
    gram = _gram(ps, kinematics, ctx_s, scalars) if ps else {}
    gram = {k: lift({tuple(int(i) for i in e[:-1]): c for e, c in p.to_dict().items()}) for k, p in gram.items()}
    mom = _ctx(ks + ps + scalars)
    zero = gens[0] * 0
    M = [[zero] * L for _ in range(L)]
    v = [[zero] * len(ps) for _ in range(L)]            # v_i = sum_a v[i][a] p_a
    w = zero
    for e in used:
        name = f"propagator {propagators[e]!r}"
        d = _split(_poly(propagators[e], mom, ks + ps + scalars, name), L + len(ps))
        quad, ext, mass = {}, {}, {}
        for ex, cs in d.items():
            idx = [k for k, m in enumerate(ex) for _ in range(m)]
            if not idx:
                mass = cs
                continue
            if len(idx) != 2 or len(cs) != 1 or any(any(s) for s in cs):
                raise ValueError(f"{name}: must be a quadratic form in the momenta minus a squared mass")
            c = next(iter(cs.values()))
            (quad if idx[0] < L else ext)[tuple(idx)] = c
        diag = {quad.get((i, i), fmpq(0)) for i in range(L)}
        if all(x == 0 for x in diag) or (any(x > 0 for x in diag) and any(x < 0 for x in diag)):
            raise ValueError(f"{name}: not of the form +-(q^2 - m^2); leave irreducible numerators out of the sectors")
        sg = 1 if any(x > 0 for x in diag) else -1       # propagator = sg (q^2 + scalar part)
        co = lambda i, j: quad.get((i, j), fmpq(0)) * sg
        for i in range(L):
            for j in range(i + 1, L):
                if co(i, j) ** 2 != 4 * co(i, i) * co(j, j):
                    raise ValueError(f"{name}: the loop momenta do not form a perfect square")
        # scalar part: -m^2 (mostly minus) or +m^2 (mostly plus)
        ms = 1 if metric == "mostly minus" else -1
        mass = {ex: c * sg * ms for ex, c in mass.items()}
        if any(c > 0 for c in mass.values()):
            raise ValueError(f"{name}: the mass term has the wrong sign for metric {metric!r} "
                             "(expected q^2 - m^2 for mostly minus, q^2 + m^2 for mostly plus)")
        a = gens[e]
        for i in range(L):
            M[i][i] = M[i][i] + a * co(i, i)
            for j in range(i + 1, L):
                M[i][j] = M[i][j] + a * (co(i, j) / 2)
                M[j][i] = M[i][j]
            for b in range(len(ps)):
                v[i][b] = v[i][b] + a * (co(i, L + b) / 2)
        for (i, j), c in ext.items():
            w = w + a * gram[i - L, j - L] * (c * sg * ms)
        if mass:
            w = w + a * lift(mass)
    U = _det(M)
    # v . adj(M) . v; the metric sign ms turns the scalar products into mostly minus ones
    vAv = zero
    for i in range(L):
        for j in range(L):
            minor = [[M[r][c] for c in range(L) if c != i] for r in range(L) if r != j]
            cof = _det(minor) if L > 1 else ring.constant(1)
            vv = zero
            for a in range(len(ps)):
                for b in range(len(ps)):
                    if not v[i][a].is_zero() and not v[j][b].is_zero():
                        vv = vv + v[i][a] * v[j][b] * gram[a, b]
            vAv = vAv + cof * vv * ((-1) ** (i + j))
    ms = 1 if metric == "mostly minus" else -1
    F = vAv * ms - U * w
    FT, UT = _split(F, n), _split(U, n)
    for s in secs:
        if not any(all(k == 0 or on for k, on in zip(ex, s)) for ex in UT):
            raise ValueError(f"sector {''.join(map(str, s))} has U = 0: fewer than {L} loops")
    if not FT:
        raise ValueError("F vanishes identically: scaleless family")
    return Symanzik(alphas, scalars, FT, UT, secs)


def symanzik_from_config(cfg: dict, scalars) -> Symanzik | None:
    """From the optional configuration keys "F" (text, or {"F": ..., "parameters": [...],
    "sectors": [...], "convention": ...}) or "family" ({"loop_momenta", "external",
    "propagators", "kinematics", "sectors", "metric"}); None if neither is given.
    "loops", if given, must agree."""
    if "F" in cfg and "family" in cfg:
        raise ValueError('give either "F" or "family", not both')
    if "F" in cfg:
        ref = {"F": cfg["F"]} if isinstance(cfg["F"], str) else dict(cfg["F"])
        keys, need = {"F", "parameters", "sectors", "convention"}, {"F"}
        make = lambda: symanzik_from_text(ref.pop("F"), scalars, **ref)
    elif "family" in cfg:
        ref = dict(cfg["family"])
        keys = {"loop_momenta", "external", "propagators", "kinematics", "sectors", "metric"}
        need = {"loop_momenta", "propagators"}
        ref.setdefault("external", [])
        ref.setdefault("kinematics", {})
        make = lambda: symanzik_from_family(scalars=scalars, **ref)
    else:
        return None
    if set(ref) - keys or need - set(ref):
        raise ValueError(f"F/family: unknown keys {sorted(set(ref) - keys)}, missing keys {sorted(need - set(ref))}")
    sy = make()
    if "loops" in cfg and int(cfg["loops"]) != sy.loops:
        raise ValueError(f'"loops" is {cfg["loops"]}, but F has degree {sy.loops + 1}, i.e. {sy.loops} loops')
    return sy


# ------------------------------------------------------------------------- choice of side
def prescribed_side(direction: dict, prescription: dict | None) -> int | None:
    """Side asked for by a prescription {variable: sign of the imaginary part}: +1, -1,
    0 (no moving variable is constrained) or None (two variables ask for opposite sides)."""
    side = 0
    for v, s in (prescription or {}).items():
        dv = to_fmpq(direction.get(v, 0))
        if dv == 0 or int(s) == 0:
            continue
        want = (1 if dv > 0 else -1) * (1 if int(s) > 0 else -1)
        if side and want != side:
            return None
        side = want
    return side


def choose_side(direction: dict, prescription: dict | None = None, test: DirectionTest | None = None,
                given: int | None = None) -> tuple[int | None, str, str]:
    """(side, reason, detail) for a line.  reason: "configuration" (side given by hand),
    "prescription", "direction test", "default" or "conflict" (side None).

    A definite direction test fixes the side.  A prescription or a given side that asks for the
    opposite is a conflict, never overruled silently."""
    p = prescribed_side(direction, prescription)
    if given is not None and int(given) not in (1, -1):
        raise ValueError(f"side must be +1 or -1, not {given!r}")
    want, reason = (int(given), "configuration") if given is not None else (p, "prescription")
    if given is not None and p == -want:
        return None, "conflict", f"the given side {want:+d} contradicts the prescription {prescription}"
    if test is not None and test.side is not None:
        if want == -test.side:
            return None, "conflict", (f"the {reason} asks for side {want:+d}, but the direction test is {test.status}: "
                                      f"m^2 - i0 corresponds to side {test.side:+d}")
        if want:
            return want, reason, "confirmed by the direction test"
        return test.side, "direction test", f"direction {test.status}"
    if want is None:
        return None, "conflict", f"two variables of the prescription {prescription} ask for opposite sides"
    how = "the direction was not tested" if test is None else f"the direction test is {test.status}"
    return (want, reason, how) if want else (1, "default", how)


# ---------------------------------------------------------------------------- base point
def base_point_test(cfg: dict, base: dict | None, params: dict | None = None) -> dict:
    """Test of the base point with the optional keys "F" or "family" of a configuration or specification.
    Status as in Symanzik.base_region, or "not tested" with the reason under "why"."""
    if "F" not in cfg and "family" not in cfg:
        return {"status": "not tested", "why": "F is not given"}
    if base is None:
        return {"status": "not tested", "why": "the base point is not known"}
    params = {k: v for k, v in (params or {}).items() if k not in ("eps", "d")}
    symanzik = symanzik_from_config(cfg, [*base, *(k for k in params if k not in base)])
    return {**symanzik.base_region(base, params), "point": {k: str(v) for k, v in base.items()}}


def base_point_messages(test: dict, real: bool = False) -> tuple[list, list]:
    """(warnings, notices) for the user about the outcome of base_point_test.  real: "real": true is set."""
    status = test["status"]
    if status == "not tested":
        if test["why"] == "F is not given":
            how = 'give "F" or the propagators ("family"), see docs/input_format.md'
        else:
            how = 'give it with the key "base" of the line'
        return [], [f"it was not tested whether the base point is Euclidean, because {test['why']}; {how}"]
    if status == "Euclidean":
        return [], []
    where = "the base point (" + ", ".join(f"{k} = {v}" for k, v in test["point"].items()) + ")"
    if status == "not Euclidean":
        if "alpha" in test:
            why = f"F = {test['F']} at " + ", ".join(f"{k} = {v}" for k, v in test["alpha"].items())
        else:
            why = "F vanishes there for all Feynman parameters"
        text = (f"{where} is not in the Euclidean region: {why}. The default sides of the paths assume a Euclidean base point; "
                'the sides must be given ("side", "sides"). The integrals are in general complex at this point, ')
        text += ('which contradicts "real": true in the input: the result is then in general wrong. ' if real
                 else 'so "real": true would be wrong. ')
        text += "The condition analyticity is not guaranteed."
        if test.get("all_coefficients_negative"):
            text += ' All coefficients of F are negative: if F was entered with the opposite sign, set "convention": "F + i0".'
        return [text], []
    return [f"{where} could not be shown to lie in the Euclidean region: F has coefficients of both signs there, and no negative "
            "value of F was found. (Positive coefficients are sufficient, not necessary.) If the point is not Euclidean, the default "
            'sides of the paths are not justified and must be given ("side", "sides"), the integrals are in general complex, so that '
            '"real": true is wrong, and the condition analyticity is not guaranteed.'], []
