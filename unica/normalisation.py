"""Declared normalisation factors of the masters.

The conditions of unica.conditions are statements about Feynman integrals.  Often the
masters of a differential equation are Feynman integrals times an algebraic factor (a
leading singularity),
    I_i = r_i F_i,     r_i = product of rational functions to rational powers,
with F_i a Feynman integral up to a factor that is regular and non-zero at the singular
point.  A factor sqrt(t - t_k) shifts every exponent by 1/2 and a factor 1/(t - t_k)
produces a pole, so the conditions have to be imposed on F = D^-1 I, D = diag(r_i).

The differential equation is not changed.  Let M_I be the loop matrix of I at the approach
point p.  Along the loop r_i picks up a phase s_i (r_i -> s_i r_i), so
    F -> diag(s_i r_i(p))^-1 M_I I(p) = S^-1 D(p)^-1 M_I D(p) F(p),    S = diag(s_i).
A constant factor in r_i conjugates loop matrix, Laurent matrices and transport matrix of F
by the same constant diagonal matrix, and the conditions on I(0) keep their row space.  So
only r_i up to a constant matters, in particular not its branch at p.  We choose the
constant so that r_i(p) = 1.  Then F(p) = I(p), the transport matrix from the base point is
unchanged, and
    M_F = S^-1 M_I,      L_n = 1/(2 pi i) oint D(t)^-1 Y(t) u^(n-1) du   (Transporter.loop).

r_i is tracked exactly: r_i = const * prod_m (t - z_m)^(e_m) with e_m rational, and along a
straight segment from a to b that avoids z_m the logarithm of t - z_m changes by the
principal value of log((b - z_m)/(a - z_m)).  This and the value of s_i need every z_m to be
either the singular point itself or clearly outside the loop (inside it, at infinity);
anything else is refused.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import sympy as sp
from flint import acb, acb_mat, fmpq, fmpq_poly

from .expr import to_fmpq
from .specification import by_master

__all__ = ["Factor", "LocalNormalisation", "parse_factor", "line_factors", "NormalisationError"]

MIN_RATIO = 1.2             # a zero of a factor must be this much farther away than the loop


class NormalisationError(ValueError):
    pass


@dataclass(frozen=True)
class Factor:
    """r(t) = const * prod_k f_k(t)^(e_k): f_k irreducible over Q (coefficients as strings,
    lowest power first), e_k a non-zero rational.  The constant is dropped."""
    powers: tuple                       # ((coefficients, exponent), ...)

    def roots(self) -> list:
        """[(z, exponent)] at the current flint precision."""
        out = []
        for coeffs, e in self.powers:
            f = fmpq_poly([fmpq(c) for c in coeffs])
            if f.degree() == 1:
                c0, c1 = f.coeffs()
                out.append((acb(-c0 / c1), e))
            else:
                out += [((z[0] if isinstance(z, tuple) else z).mid(), e) for z in f.complex_roots()]
        return out


# -------------------------------------------------------------------------- reading
def _symbol_table(names) -> dict:
    return {str(v): sp.Symbol(str(v)) for v in names}


def _rational(e, what) -> sp.Rational:
    e = sp.nsimplify(e) if e.is_Float else sp.simplify(e)
    if not e.is_Rational:
        raise NormalisationError(f"{what}: exponent {e} is not a rational number")
    return e


def parse_factor(text, line_values: dict, params: dict | None = None) -> Factor:
    """Read r(t).  line_values: {variable: expression in the line parameter t as a sympy
    expression in the symbol _t}; params: exact values of eps, masses, ..."""
    text = str(text)
    params = dict(params or {})
    try:
        expr = sp.sympify(text, locals=_symbol_table([*line_values, *params]), rational=True)
    except (sp.SympifyError, SyntaxError, TypeError) as e:
        raise NormalisationError(f"cannot read the normalisation factor {text!r}: {e}") from None
    subs = {sp.Symbol(k): _to_sympy(v) for k, v in params.items()}
    subs.update({sp.Symbol(k): v for k, v in line_values.items()})
    unknown = {str(s) for s in expr.free_symbols} - {str(s) for s in subs}
    if unknown:
        raise NormalisationError(f"normalisation factor {text!r}: no value for {', '.join(sorted(unknown))}")
    acc: dict = {}
    _collect(expr, sp.Integer(1), subs, acc, text)
    return Factor(tuple((c, e) for c, e in sorted(acc.items()) if e != 0))


def _to_sympy(v) -> sp.Rational:
    q = to_fmpq(v if not isinstance(v, (float,)) else str(v))
    return sp.Rational(int(q.p), int(q.q))


_T = sp.Symbol("_t")


def _collect(expr, power, subs, acc, text):
    """Add expr^power to acc = {coefficients of an irreducible polynomial: exponent}."""
    if expr.is_Mul:
        for x in expr.args:
            _collect(x, power, subs, acc, text)
        return
    if expr.is_Pow:
        _collect(expr.base, power * _rational(expr.exp.subs(subs, simultaneous=True), text), subs, acc, text)
        return
    value = expr.subs(subs, simultaneous=True)
    if not value.has(_T):
        if sp.simplify(value) == 0:
            raise NormalisationError(f"normalisation factor {text!r} vanishes identically on the line")
        if not value.is_finite:
            raise NormalisationError(f"normalisation factor {text!r} is infinite on the line")
        return                                                       # constants are irrelevant
    num, den = sp.fraction(sp.together(value))
    for part, sign in ((num, 1), (den, -1)):
        try:
            poly = sp.Poly(part, _T, domain="QQ")
        except (sp.PolynomialError, sp.CoercionFailed):
            raise NormalisationError(f"normalisation factor {text!r}: {expr} is not a rational function with "
                                     "rational coefficients; write r as a product of rational functions to "
                                     "rational powers") from None
        if poly.is_zero:
            raise NormalisationError(f"normalisation factor {text!r} vanishes identically on the line")
        coeffs = [fmpq(int(c.p), int(c.q)) for c in reversed(poly.all_coeffs())]
        for f, mult in fmpq_poly(coeffs).factor()[1]:
            key = tuple(str(c) for c in (f / f.leading_coefficient()).coeffs())
            e = power * mult * sign
            acc[key] = acc.get(key, Fraction(0)) + Fraction(int(e.p), int(e.q))


def line_factors(declared: dict | None, de, variables=None) -> dict:
    """{master index: Factor} on one line.

    declared: {master index or name: expression}.  The expressions use the variables of the
    differential equation, eps and the parameters of the specification; `t` is the line
    parameter unless the differential equation has a variable of that name.
    de: the LineDE; de.meta["line"] = {"x0", "dir"} and de.meta["params"] as set by
    DESystem.restrict.  variables: names of the variables of the differential equation."""
    if not declared:
        return {}
    line = de.meta.get("line")
    values = {"t": _T}
    if line:
        for v, x in line["x0"].items():
            values[v] = _to_sympy(x) + _to_sympy(line["dir"].get(v, "0")) * _T
    else:
        values.update({v: _T for v in variables or []})
    params = {k: v for k, v in de.meta.get("params", {}).items() if k not in values}
    masters = list(de.masters) or [str(i) for i in range(de.n)]
    out = {i: parse_factor(text, values, params) for i, text in by_master(declared, masters, "normalisation").items()}
    return {i: f for i, f in out.items() if f.powers}


# ------------------------------------------------------------------- at one point
class LocalNormalisation:
    """The factors r_i, with r_i(p) = 1, along the loop of one route (create it inside the
    `precision` block in which it is used)."""

    def __init__(self, factors: dict, route):
        self.roots = {i: f.roots() for i, f in factors.items()}
        at_infinity = route.target == "inf"
        centre = 0j if at_infinity else complex(route.target)
        r = abs(route.loop[0] - centre)
        self.phase = {}
        for i, roots in self.roots.items():
            winding = Fraction(0)
            for z, e in roots:
                d = abs(complex(z) - centre)
                if at_infinity:
                    ok, inside = d * MIN_RATIO <= r, True
                elif d <= 1e-9 * r:
                    ok, inside = True, True
                else:
                    ok, inside = d >= MIN_RATIO * r, False
                if not ok:
                    where = "outside or close to" if at_infinity else "inside or close to"
                    raise NormalisationError(
                        f"the normalisation factor of master {i} has a zero or singularity at t = "
                        f"{complex(z):.6g}, {where} the loop of radius {r:.4g} around {route.target}, which is not "
                        "the singular point itself: its phase along the loop is not that of the point"
                        + ("" if at_infinity else "; use a smaller rho"))
                if inside:
                    winding += e
            self.phase[i] = -winding if at_infinity else winding       # s_i = exp(2 pi i phase)

    def loop_matrix(self, M: acb_mat) -> acb_mat:
        """M_F = S^-1 M_I."""
        rows = M.tolist()
        for i, w in self.phase.items():
            if w.denominator != 1:
                s_inv = (acb(fmpq(-2 * w.numerator, w.denominator))).exp_pi_i()
                rows[i] = [(x * s_inv).mid() for x in rows[i]]
        return acb_mat(rows)
