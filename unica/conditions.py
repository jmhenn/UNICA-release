"""Linear conditions on the boundary vector I(0) from local exponent classes that the
integrals cannot contain.

Let T map I(0) to I(p) along the route (p = approach point) and let M be the loop matrix at
p, with class projectors Pi_c (unica.classes).  Near the point every solution is a sum over
classes (t - t_k)^(f + a*eps) * (Laurent series) * logarithms.  Forbidding a set F of
classes is the linear condition
    sum_{c in F} Pi_c  T I(0) = 0,
and forbidding logarithms in class c is  (M - mu_c) Pi_c T I(0) = 0.  Loop matrices do not
see integer exponents; that the class a = 0, f = 0 has no pole is therefore imposed on the
Laurent coefficients of the solution on the loop circle (Transporter.loop).

The public interface has two named conditions and custom predicates:

  exponent
      The exponent condition (eps < 0, physical sheet), the default: no term with a > 0,
      and the terms with a = 0 have no fractional power and no logarithm.  Terms with a < 0
      are allowed.  It applies at finite real singular points and holds in every basis that is
      a rational combination of Feynman integrals; square roots in the normalisation of the
      basis integrals are declared with the specification key "normalisation"
      (unica.normalisation).  Refused at infinity and for eps >= 0.
  analyticity
      The analyticity condition (never a default): the integrals are analytic at the point,
      so terms with a < 0 are excluded too.  It applies in the interior of the Euclidean region
      and at points where the Landau equations have no solution.
  {"forbid": "<expression>", "nolog": "<expression>", "nopole": true|false, "name": "..."}
      Custom condition.  The expressions use a (int or Fraction), f (Fraction), comparisons,
      and / or / not, e.g. {"forbid": "a > 0 or f != 0"}.  "nopole" adds: the class
      a = 0, f = 0 has no logarithm and no pole.

The table DIAGNOSTICS holds further conditions for the tests; ALIASES holds alternative names.
The user chooses the conditions at each point; unica applies what the specification asks for
and records it.
"""
from __future__ import annotations

import ast
import math
import operator
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Callable

import flint
import mpmath as mp
import numpy as np
from flint import acb, acb_mat

from .classes import Census
from .linalg import gram_eigh, identity, independent_row_indices, numeric_rank, orthonormal_image, to_numpy
from .speed import options
from .transport import maxabs

__all__ = ["Condition", "ConditionBlock", "CONDITIONS", "DIAGNOSTICS", "ALIASES",
           "resolve", "current_label", "condition_blocks", "requested_conditions"]


# --------------------------------------------------------------------- definitions
@dataclass(frozen=True)
class Condition:
    """A condition at one singular point, as predicates on the classes (a, f)."""
    name: str
    forbid: Callable                    # (a, f) -> bool: the class does not occur
    nolog: Callable                     # (a, f) -> bool: the class occurs without logarithm
    nopole: bool = False                # the class a = 0, f = 0 has no pole (implies no logarithm)
    finite_eps_negative: bool = False   # a statement for eps < 0 at finite points only
    meaning: str = ""


def _never(a, f):
    return False


def _always(a, f):
    return True


def _analytic_class(a, f):
    return a == 0 and f == 0


CONDITIONS = {c.name: c for c in (
    Condition("exponent",
              forbid=lambda a, f: a > 0 or (a == 0 and f != 0), nolog=lambda a, f: a == 0,
              finite_eps_negative=True,
              meaning="no term with a > 0; the part with a = 0 has no fractional power and no logarithm"),
    Condition("analyticity",
              forbid=lambda a, f: not _analytic_class(a, f), nolog=_analytic_class, nopole=True,
              meaning="analytic at the point"),
)}

DIAGNOSTICS = {c.name: c for c in (
    Condition("exponent_no_pole",
              forbid=lambda a, f: a > 0 or (a == 0 and f != 0), nolog=lambda a, f: a == 0,
              nopole=True, finite_eps_negative=True,
              meaning="no term with a > 0; the terms with a = 0 form a power series"),
    Condition("P", forbid=lambda a, f: a > 0, nolog=_never, meaning="no term with a > 0"),
    Condition("L", forbid=_never, nolog=_analytic_class, meaning="no logarithm in the class a = 0, f = 0"),
    Condition("R", forbid=lambda a, f: not _analytic_class(a, f), nolog=_analytic_class,
              meaning="single valued around the point; poles are allowed"),
    Condition("N", forbid=_never, nolog=_always,
              meaning="no logarithm in any class "),
)}

# alternative names in specification files, block files and selections
ALIASES = {"F": "exponent", "A": "analyticity"}


def current_label(label: str) -> str:
    """A block label or label pattern "<line>:t=<point>:<condition>" with the main name of the condition."""
    head, sep, name = label.rpartition(":")
    return head + sep + ALIASES.get(name, name) if sep else label

_CUSTOM_KEYS = {"forbid", "nolog", "nopole", "name"}
_ALLOWED = (ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.USub,
            ast.Compare, ast.Name, ast.Load, ast.Constant, ast.Gt, ast.GtE, ast.Lt, ast.LtE,
            ast.Eq, ast.NotEq, ast.BinOp, ast.Div)
_COMPARE = {ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Lt: operator.lt, ast.LtE: operator.le,
            ast.Eq: operator.eq, ast.NotEq: operator.ne}


def _predicate(expr: str) -> Callable:
    """Class predicate (a, f) -> bool.  All numbers are exact: 1/3 is a Fraction."""
    try:
        tree = ast.parse(str(expr), mode="eval")
        ok = all(isinstance(x, _ALLOWED) for x in ast.walk(tree)) and isinstance(_value(tree.body, 1, Fraction(0)), bool)
    except (SyntaxError, ValueError, TypeError, ZeroDivisionError):
        ok = False
    if not ok:
        raise ValueError(f"unsupported expression in class predicate: {expr!r}")
    return lambda a, f: _value(tree.body, a, f)


def _value(x, a, f):
    if isinstance(x, ast.BoolOp):
        values = [_value(v, a, f) for v in x.values]
        if not all(isinstance(v, bool) for v in values):
            raise ValueError("and / or need comparisons")
        return all(values) if isinstance(x.op, ast.And) else any(values)
    if isinstance(x, ast.UnaryOp):
        v = _value(x.operand, a, f)
        if isinstance(v, bool) != isinstance(x.op, ast.Not):
            raise ValueError("not needs a comparison, a sign needs a number")
        return not v if isinstance(x.op, ast.Not) else -v
    if isinstance(x, ast.Compare):
        values = [_value(v, a, f) for v in [x.left, *x.comparators]]
        if any(isinstance(v, bool) for v in values):
            raise ValueError("comparisons need numbers")
        return all(_COMPARE[type(op)](u, v) for op, u, v in zip(x.ops, values, values[1:]))
    if isinstance(x, ast.BinOp):
        return Fraction(_value(x.left, a, f)) / Fraction(_value(x.right, a, f))
    if isinstance(x, ast.Name) and x.id in ("a", "f"):
        return Fraction(a if x.id == "a" else f)
    if isinstance(x, ast.Constant) and isinstance(x.value, bool):
        return x.value
    if isinstance(x, ast.Constant) and isinstance(x.value, (int, float)):
        return Fraction(repr(x.value))
    raise ValueError("unsupported")


def resolve(entry) -> Condition:
    """The Condition meant by one entry of a "conditions" list (name, alias or custom dict)."""
    if isinstance(entry, Condition):
        return entry
    if isinstance(entry, str):
        name = ALIASES.get(entry, entry)
        found = CONDITIONS.get(name) or DIAGNOSTICS.get(name)
        if found is None:
            raise ValueError(f"unknown condition {entry!r}; known: {', '.join(CONDITIONS)}")
        return found
    if isinstance(entry, dict):
        extra = {k for k in entry if k not in _CUSTOM_KEYS and k not in ("reason", "comment") and not k.startswith("_")}
        if extra or not set(entry) & {"forbid", "nolog", "nopole"}:
            raise ValueError(f"custom condition {entry!r}: use the keys forbid, nolog, nopole, name")
        nolog, nopole = _predicate(entry.get("nolog", "False")), bool(entry.get("nopole", False))
        return Condition(str(entry.get("name", "custom")),
                         forbid=_predicate(entry.get("forbid", "False")),
                         nolog=(lambda a, f: _analytic_class(a, f) or nolog(a, f)) if nopole else nolog,
                         nopole=nopole, meaning="; ".join(f"{k}: {v}" for k, v in entry.items() if k in _CUSTOM_KEYS - {"name"}))
    raise ValueError(f"cannot read the condition {entry!r}")


def requested_conditions(entry: dict, key: str = "conditions", old_key: str = "rows") -> list:
    """The conditions list of a specification entry ("rows" is an alternative key)."""
    if key in entry and old_key in entry and entry[key] != entry[old_key]:
        raise ValueError(f"both {key!r} and {old_key!r} are given, with different content")
    found = entry.get(key, entry.get(old_key, []))
    return [found] if isinstance(found, (str, dict)) else list(found or [])


# -------------------------------------------------------------------------- blocks
@dataclass
class ConditionBlock:
    """The linear conditions  matrix . I(0) = 0  from one condition at one point."""
    label: str                              # "<line>:t=<point>:<condition>"
    kind: str                               # name of the condition
    rank: int                               # number of independent conditions (from the census)
    matrix: acb_mat = field(repr=False)     # rank x N
    meta: dict = field(default_factory=dict)


def condition_blocks(cen: Census, T: acb_mat, conditions, label: str, meta: dict | None = None,
                     laurent=None, dps: int | None = None) -> list:
    """One ConditionBlock on I(0) for each condition (names, custom dicts or Condition) at a
    point with census `cen` and transport matrix T.  T = None: conditions on I(p), p the start of the loop.
    laurent: matrices L_n (n = 1..pmax) with c_{-n} = L_n I(p); needed if a condition has
    `nopole`.  dps: working precision (default: that of flint).

    Ranks and independent rows are decided at full precision in the balanced frame of the
    census; RankError if they are not clear."""
    dps = dps or int((flint.ctx.prec - 32) / 3.3219280948873626)
    out, used = [], {}
    for entry in conditions:
        cond = resolve(entry)
        used[cond.name] = used.get(cond.name, 0) + 1
        name = cond.name if used[cond.name] == 1 else f"{cond.name}#{used[cond.name]}"
        C, rank, noise = _local_condition(cen, cond, dps)
        base = _select_rows(cen, C, rank, dps, noise)
        info = dict(meta or {}, meaning=cond.meaning)
        if cond.nopole:
            if laurent is None:
                raise ValueError(f"{label}: condition {name} needs the Laurent matrices")
            local, rank, pole = _with_pole_conditions(cen, cond, base, rank, laurent, dps)
            info.update(pole)
        else:
            local = base
        matrix = acb_mat(0, cen.M.ncols()) if not rank else local if T is None else (local * T).mid()
        out.append(ConditionBlock(f"{label}:{name}", cond.name, rank, matrix, info))
    return out


def _local_condition(cen: Census, cond: Condition, dps: int) -> tuple[acb_mat | None, int, float]:
    """Condition matrix in the local frame (N x N), its rank, and the estimated absolute error of
    its entries in the balanced frame; the pole part is separate."""
    C, rank, noise = None, 0, 0.0
    for c in cen.classes:
        if cond.forbid(c.a, c.f):
            X, r, err = c.proj, c.mult, c.nil_noise if c.proj_noise is None else c.proj_noise
        elif cond.nolog(c.a, c.f) and c.log_order > 0:
            X, err = cen.nilpotent(c)
            r = numeric_rank(cen.balanced(X), dps, err)
        else:
            continue
        if r == 0:
            continue
        C = X if C is None else C + X
        rank += r
        noise = max(noise, c.nil_noise) if c.proj_noise is None else noise + err
    return C, rank, noise


def _select_rows(cen: Census, C, rank: int, dps: int, noise: float) -> acb_mat | None:
    """`rank` linearly independent rows of C, chosen in the balanced frame."""
    if rank == 0:
        return None
    B = cen.balanced(C)
    rows = C.tolist()
    if not isinstance(noise, np.ndarray):
        noise = max(noise, 10.0 ** (-dps) * maxabs(B))
    return acb_mat([rows[i] for i in independent_row_indices(B, rank, dps, noise)])


def _with_pole_conditions(cen: Census, cond: Condition, base, rankC: int, laurent, dps: int):
    """Conditions for "the class a = 0, f = 0 has no pole", appended to `base`, the rankC
    independent rows of the monodromy condition (which already forbids logarithms in that class).

    The solutions of the class without logarithm form the space E = ker(M - 1) within the
    class; on E the Laurent sums L_n are the pole coefficients c_{-n}.  With an orthonormal
    basis V of E, the pole conditions are (L_n V) V^H Pi_0 I(p) = 0.  Their rank is at most
    dim E by construction and is decided on the singular values of the stacked L_n V.

    Masters of very different size would hide a small pole behind the rounding noise of a
    large master.  The decision is therefore taken for I_i / d_i, where d_i is the size that
    master i reaches on the loop circle for solutions of unit size at p.  Then L_n V holds
    pole coefficients of unit-norm solutions, in units of the loop radius: values of order
    one, or rounding noise.  The threshold is 10^(-dps/2); values on its two sides that are
    not clearly separated are an error.
    Returns (matrix or None, rank, information for the record)."""
    n = cen.M.nrows()
    c0 = cen.get(0, 0)
    if c0 is None or not laurent or cond.forbid(0, Fraction(0)):
        return base, rankC, {"pole_order": 0}
    X, dimE = None, c0.mult
    if c0.log_order > 0:
        X, err = cen.nilpotent(c0)
        dimE -= numeric_rank(cen.balanced(X), dps, err)
    if dimE == 0:
        return base, rankC, {"pole_order": 0}
    d = _sizes([cen.M, *laurent])
    proj, laurent = _rescaled(c0.proj, d), [_rescaled(L, d) for L in laurent]
    V = orthonormal_image(proj, dimE, dps) if options.count and X is None else None
    if V is None:                                        # orthonormal basis of E
        _, Q = gram_eigh([identity(n) - proj] + ([_rescaled(X, d)] if X is not None else []), dps)
        V = _columns(Q, range(dimE))
    Vh = V.conjugate().transpose()
    H = [(L * V).mid() for L in laurent]
    scale = max([1.0] + [float(np.linalg.norm(to_numpy(L))) for L in laurent])
    if options.count:
        top = math.sqrt(sum(np.linalg.norm(to_numpy(h)) ** 2 for h in H)) / scale
        if top < 10.0 ** (-0.7 * dps):                   # all singular values are far below the threshold
            return base, rankC, {"pole_order": 0, "pole_sv_log10": [round(math.log10(max(top, 1e-300)), 1)]}
    with mp.workdps(2 * dps + 20):
        ev, U = gram_eigh(H, dps)
        sv = [mp.sqrt(max(x, mp.mpf(10) ** (-4 * dps))) / scale for x in ev]
        thr = mp.mpf(10) ** (-mp.mpf(dps) / 2)
        keep = [k for k in range(dimE) if sv[k] > thr]
        info = {"pole_sv_log10": [round(float(mp.log10(x)), 1) for x in sv]}
        noise = max([mp.mpf(10) ** (-dps)] + [x for x in sv if x <= thr])
        if keep and min(sv[k] for k in keep) < noise * mp.mpf(10) ** (mp.mpf(dps) / 8):
            raise ValueError("cannot decide whether the class a = 0, f = 0 has a pole: log10 of the singular values of "
                             f"the pole coefficients {info['pole_sv_log10']}; raise dps")
        order = max([k for k, Hk in enumerate(H, start=1) if np.linalg.norm(to_numpy(Hk)) > float(thr) * scale], default=0)
    if order == len(laurent):
        raise ValueError(f"pole of order >= {order} in the class a = 0, f = 0: raise classes.pmax")
    info["pole_order"] = order
    if not keep:
        return base, rankC, info
    pole = (_columns(U, keep).conjugate().transpose() * _over(Vh, d) * c0.proj).mid()
    matrix = pole if base is None else acb_mat(base.tolist() + pole.tolist())
    return matrix, rankC + len(keep), info


def _sizes(mats) -> list:
    """Powers of two d_i >= 1: the largest norm of row i in the matrices."""
    norms = np.max([np.linalg.norm(to_numpy(X), axis=1) for X in mats], axis=0)
    if not np.all(np.isfinite(norms)):
        raise ValueError("the solution on the loop circle exceeds the range of double precision: rescale the masters")
    return [acb(2) ** int(np.ceil(np.log2(max(1.0, x)))) for x in norms]


def _columns(X: acb_mat, idx) -> acb_mat:
    return acb_mat([[row[k] for k in idx] for row in X.tolist()])


def _over(X: acb_mat, d) -> acb_mat:
    """X diag(d)^-1."""
    return acb_mat([[x / di for x, di in zip(row, d)] for row in X.tolist()])


def _rescaled(X: acb_mat, d) -> acb_mat:
    """diag(d)^-1 X diag(d)."""
    return acb_mat([[x * dj / di for x, dj in zip(row, d)] for row, di in zip(X.tolist(), d)])
