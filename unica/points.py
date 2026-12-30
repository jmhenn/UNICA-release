"""One singular point of one line: what is asked for, and its computation.

`prepare_points` turns the lines of a specification into a flat list of PointTask.  A task
and the PassSettings hold plain data only, so `compute_point` can run in the present process
or in a worker (unica.parallel) with the same result.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import cached_property

import sympy as sp
from flint import acb, acb_mat

from . import compiled
from .classes import CensusError, census
from .conditions import ConditionBlock, condition_blocks, requested_conditions, resolve
from .de import LineDE, _frac, rescaled, rescaling
from .expr import ExprError, to_fmpq
from .kernel import KernelError
from .normalisation import LocalNormalisation, line_factors
from .paths import DEFAULT_SIDE_REASON, RESOLUTION, default_side, route_to
from .specification import line_name
from .speed import options
from .transport import RowTransporter, Transporter, precision

__all__ = ["PassSettings", "PointTask", "PointResult", "LineContext", "prepare_points", "compute_point"]


@dataclass(frozen=True)
class PassSettings:
    """Numerical settings of one pass."""
    eps: Fraction
    dps: int
    rho: Fraction
    amax: int = 8
    dmax: int = 4
    adenom: int = 2
    pmax: int = 6

    @classmethod
    def from_spec(cls, spec: dict, dps: int, rho) -> "PassSettings":
        window = {k: int(v) for k, v in spec.get("classes", {}).items() if k in ("amax", "dmax", "adenom", "pmax")}
        out = cls(eps=_frac(spec["eps"]), dps=int(dps), rho=_frac(rho), **window)
        if not 0 < out.rho < 1:
            raise ValueError(f"rho = {out.rho}: must lie between 0 and 1 (a larger loop can enclose other points)")
        if out.dps < 15:
            raise ValueError(f"dps = {out.dps}: at least 15 digits are needed")
        return out


@dataclass(frozen=True)
class PointTask:
    """The conditions requested at one singular point, with the choice of path."""
    index: int                          # position in the full list of points of the specification
    line: str                           # name of the line
    line_index: int
    t: str                              # the point as written in the specification
    target: complex | str               # its position, or "inf"
    side: int = 1
    sides: dict = field(default_factory=dict)       # {intermediate point: side}
    path: tuple | None = None                       # explicit vertices
    conditions: tuple = ()                          # names or custom dicts
    factors: dict = field(default_factory=dict)     # {master index: Factor}
    side_reason: str = "not stated"                 # as given in the specification

    @property
    def label(self) -> str:
        return f"{self.line}:t={self.t}"


@dataclass
class PointResult:
    blocks: list                        # ConditionBlock
    record: dict                        # see docs/result_format.md, "points"

    def message(self) -> str:
        r = self.record
        found = ", ".join(f"{name}: {k}" for name, k in r["conditions"].items()) or "none requested"
        return f"  {r['line']}:t={r['t']}: classes {format_classes(r['classes'])}; conditions {found}  ({r['seconds']} s)"\
            + "".join(f"\n    note: {x}" for x in r.get("notes", []))


class LineContext:
    """A line DE with its singular points and transporter at one precision (create it inside
    the `precision` block in which it is used).  `singular` holds doubles; the transporter puts
    the centre of a loop at the exact position."""

    def __init__(self, de: LineDE, dps: int):
        with precision(dps):            # singular_points may change the flint precision slightly
            points = de.singular_points(dps=dps + 10)
            self.scale = self.frame = None      # I_i = 2^(d_i) J_i, J transported (option rescale)
            if options.noise and not options.rescale:
                if "_rescaling" not in de.meta:
                    de.meta["_rescaling"] = rescaling(de)
                self.frame = de.meta["_rescaling"]
            if options.rescale:
                if "_rescaling" not in de.meta:
                    de.meta["_rescaling"] = rescaling(de)
                if any(de.meta["_rescaling"]):
                    self.scale = self.frame = de.meta["_rescaling"]
                    de = rescaled(de, self.scale)
        self.singular = [p.value for p in points]
        self.transporter = Transporter(de, points)

    def to_original(self, blocks) -> None:
        """Conditions on J(0), the masters that were transported, to conditions on I(0); with the option `noise` also
        the frame in which the entries of a row are of comparable size.  Every result with rows has to pass here."""
        if self.scale is not None:
            f = [acb(2) ** (-d) for d in self.scale]
            for b in blocks:
                if b.rank:
                    b.matrix = acb_mat([[x * y for x, y in zip(row, f)] for row in b.matrix.tolist()])
        if options.noise and self.frame is not None:
            for b in blocks:
                b.meta["frame_log2"] = list(self.frame)

    @cached_property
    def rows(self) -> RowTransporter | None:
        """The transport of rows; None without the compiled kernel."""
        return RowTransporter(self.transporter) if options.compiled and compiled.library("_ckern") is not None else None

    def prepare(self, s: PassSettings) -> None:
        """What the exact analysis of all points of the line shares."""
        if options.local and not hasattr(self, "local_analysis"):
            from .exact import LocalAnalysis
            self.local_analysis = LocalAnalysis(self.transporter.de, s.eps, s.amax, s.dmax, s.adenom)

    def announce(self, tasks, rho) -> None:
        """All points that will be computed on this line: tells which steps of the paths are shared."""
        paths = []
        for t in tasks:
            if options.apparent and t.target != "inf" and not t.factors and _is_at(t.target, self.transporter.apparent):
                continue
            try:
                paths.append(_route(t, _obstacles(t, self), float(rho)).path)
            except ValueError:                          # reported when the point is computed
                pass
        self.transporter.plan_for(paths)


def _text_of(points) -> str:
    return ", ".join(p.label() for p in points)


def _locate(t, points, dps: int):
    """The singular point written as t in the specification, and its index in `points`.

    An exact number (rational, decimal, or an algebraic expression such as "sqrt(2) - 1")
    must be the point exactly.  A root that is not rational may also be given by its decimal
    value to at least ten digits, as the planner writes it."""
    text = str(t).strip()
    if text == "inf":
        return "inf", None
    missing = ValueError(f"t = {t} is not a singular point of the line DE; its singular points: {_text_of(points)}")
    try:
        q = Fraction(text)
    except ValueError:
        try:
            r = to_fmpq(text)
            q = Fraction(int(r.p), int(r.q))
        except (ExprError, ZeroDivisionError):
            q = None
    if q is not None:
        for k, p in enumerate(points):
            if p.exact == q:
                return p.value, k
        z, exact = complex(q), False
    else:
        try:
            z, exact = complex(text.replace(" ", "").replace("i", "j").replace("I", "j")), False
        except ValueError:
            try:
                expr = sp.sympify(text)
                z, exact = complex(sp.N(expr, 30)), not expr.has(sp.Float)
            except (sp.SympifyError, TypeError, SyntaxError):
                raise ValueError(f"cannot read the point t = {t!r}") from None
    roots = [(abs(p.value - z), k) for k, p in enumerate(points) if p.exact is None]
    if not roots or min(roots)[0] > RESOLUTION * abs(z):
        raise missing
    p, k = points[min(roots)[1]], min(roots)[1]
    if exact:                                           # Newton residual of the irreducible factor at t
        poly = sp.Poly([sp.Rational(int(c.p), int(c.q)) for c in reversed(p.factor.coeffs())], sp.Symbol("t"))
        value, slope = (sp.N(f.as_expr().subs(sp.Symbol("t"), expr), dps + 10) for f in (poly, poly.diff()))
        if abs(value) > abs(slope) * sp.Float(10) ** (-dps):
            raise missing
    return p.value, k


def _sign(value, where: str) -> int:
    if isinstance(value, str) and value.strip() in ("1", "+1", "-1"):
        value = int(value)
    if isinstance(value, bool) or value not in (1, -1):
        raise ValueError(f"{where}: a side is +1 or -1, not {value!r}")
    return int(value)


def _side(P: dict, L: dict, target, where: str) -> tuple[int, str]:
    """(side, reason) for a point.  A side given for the point or for the line is taken as it
    is, for points on both sides of the base point.  If none is given the side is
    unica.paths.default_side: above beyond the base point, below behind it."""
    for src in (P, L):
        if "side" in src:
            return _sign(src["side"], where), str(P.get("side_reason") or L.get("side_reason") or "not stated")
    return default_side(target), str(P.get("side_reason") or L.get("side_reason") or DEFAULT_SIDE_REASON)


def _check_route(task: PointTask, singular, rho: float) -> None:
    """Refuse before computing what the path cannot do (unica.paths raises)."""
    try:
        _route(task, [p.value for p in singular], rho)
    except ValueError as e:
        raise ValueError(f"{task.label}: {e}") from None


def _route(task: PointTask, values, rho: float):
    return route_to(task.target, values, side=task.side, sides=task.sides or None, rho=rho,
                    path=list(task.path) if task.path is not None else None)


def prepare_points(spec: dict, lines, settings: PassSettings) -> tuple[list, list]:
    """(all PointTask of a specification in its order, skipped points).  The points that are
    covered by "default_conditions" follow the listed points of their line.

    A condition that is a statement for real points (the exponent condition) is applied as a default at
    real points only; the complex points left out are returned as skipped,
    [{"line", "t", "conditions", "why"}].
    lines: [(line entry of the specification, LineDE)]."""
    tasks, skipped, names = [], [], set()
    for k, (L, de) in enumerate(lines):
        name = line_name(L, k)
        if name in names:
            raise ValueError(f"two lines have the name {name!r}")
        names.add(name)
        singular = de.singular_points(dps=settings.dps + 10)
        variables = de.meta.get("vars")
        factors = {**line_factors(spec.get("normalisation"), de, variables),
                   **line_factors(L.get("normalisation"), de, variables)}
        entries, listed = [], set()
        for P in L.get("points", []):
            target, i = _locate(P["t"], singular, settings.dps)
            listed.add(i)
            entries.append((target, P, requested_conditions(P)))
        default = requested_conditions(L, "default_conditions", "default_rows")
        for i, p in enumerate(singular if default else []):
            if i in listed:
                continue
            left_out = [] if p.is_real else [c for c in default if resolve(c).finite_eps_negative]
            if left_out:
                skipped.append({"line": name, "t": p.label(), "conditions": left_out,
                                "why": "default conditions of this kind are applied at real points only"})
            use = [c for c in default if c not in left_out]
            if use:
                entries.append((p.value, {"t": p.label()}, use))
        seen: dict = {}
        for target, P, conditions in entries:
            t = str(P["t"])
            seen[t] = seen.get(t, 0) + 1
            where = f"{name}:t={t}"
            side, side_reason = _side(P, L, target, where)
            task = PointTask(
                index=len(tasks), line=name, line_index=k, t=t if seen[t] == 1 else f"{t}#{seen[t]}", target=target,
                side=side,
                sides={int(a): _sign(b, where) for a, b in P.get("sides", {}).items()},
                path=tuple(complex(sp.N(sp.sympify(str(v)), 30)) for v in P["path"]) if "path" in P else None,
                conditions=tuple(conditions), factors=factors, side_reason=side_reason)
            _check_conditions(task, settings.eps)
            _check_route(task, singular, float(settings.rho))
            tasks.append(task)
    return tasks, skipped


def _check_conditions(task: PointTask, eps: Fraction) -> None:
    for c in map(resolve, task.conditions):
        if not c.finite_eps_negative:
            continue
        if task.target == "inf":
            raise ValueError(f"{task.label}: the {c.name} condition is not valid at infinity")
        if eps >= 0:
            raise ValueError(f"{task.label}: the {c.name} condition is a statement for eps < 0 (eps = {eps})")


def _is_at(z, points) -> bool:
    return any(abs(z - a) <= 1e-14 * max(1.0, abs(a)) for a in points)


def _obstacles(task: PointTask, context: LineContext) -> list:
    """The singular points the path has to respect: where every solution is analytic the side does not
    matter.  All of them if the task fixes sides or a path, or has row factors."""
    if not options.apparent or task.sides or task.path is not None or task.factors:
        return context.singular
    apparent = context.transporter.apparent
    return [z for z in context.singular if z == task.target or not _is_at(z, apparent)]


def _apparent_point(task: PointTask, context: LineContext, start: float) -> PointResult | None:
    """The result at a point where every solution is analytic (exact test, unica.kernel.is_apparent): the
    loop matrix is 1, there is no pole and hence no condition.  None if this shortcut does not apply."""
    if not options.apparent or task.target == "inf" or task.factors or not _is_at(task.target, context.transporter.apparent):
        return None
    conditions = list(map(resolve, task.conditions))
    if any(c.forbid(0, Fraction(0)) for c in conditions):
        return None
    n = context.transporter.n
    return _nothing(task, n, [{"a": 0, "f": "0", "mult": n, "logs": 0}], start, "every solution is analytic here (exact test): "
                    "no condition, nothing computed", apparent=True)


def _nothing(task: PointTask, n: int, classes: list, start: float, note: str, **extra) -> PointResult:
    """The result at a point that is known to give no condition."""
    conditions = list(map(resolve, task.conditions))
    blocks, names = [], []
    for c in conditions:
        names.append(c.name if c.name not in names else f"{c.name}#{1 + sum(d.name == c.name for d in conditions[:len(names)])}")
        info = {"point": task.index, "line": task.line, "t": task.t, "meaning": c.meaning, **({"pole_order": 0} if c.nopole else {})}
        blocks.append(ConditionBlock(f"{task.label}:{names[-1]}", c.name, 0, acb_mat(0, n), info))
    record = {"index": task.index, "line": task.line, "t": task.t, "classes": classes,
              "conditions": {x: 0 for x in names},
              "poles": {x: {"order": 0, "sv_log10": []} for x, c in zip(names, conditions) if c.nopole},
              "path": {"side": task.side, "side_reason": task.side_reason, "vertices": [], "passed": []}, "errors": {},
              "trace_error": "0", **extra, "seconds": round(time.time() - start, 2), "notes": [note]}
    return PointResult(blocks, record)


def local_structures(items, lines) -> list:
    """The exact local structure (unica.exact) for each (task, settings); None for a point with row factors."""
    from .exact import LocalAnalysis
    found, out, singular = {}, [], {}
    for task, s in items:
        if task.factors:
            out.append(None)
            continue
        de, key = lines[task.line_index][1], (task.line_index, s.eps, s.amax, s.dmax, s.adenom)
        if key not in found:
            found[key] = LocalAnalysis(de, *key[1:])
        if task.line_index not in singular:
            singular[task.line_index] = de.singular_points()
        point = "inf" if task.target == "inf" else min(singular[task.line_index], key=lambda p: abs(p.value - task.target))
        out.append(found[key].at(point))
    return out


def without_condition(task: PointTask, de: LineDE, structure, rho) -> PointResult | None:
    """The result if the exact local structure says that the requested conditions are empty, otherwise None."""
    ranks = structure.ranks(task.conditions) if structure is not None and task.conditions else None
    if ranks is None or any(ranks):
        return None
    r = _nothing(task, de.n, structure.table(), time.time(), "the exponents and local solutions, known exactly, are all allowed: "
                 "no condition, nothing computed", exact=0)
    route = _route(task, [p.value for p in de.singular_points()], float(rho))
    r.record["path"] = {**route_record(route, task), "vertices": []}
    r.record["seconds"] = round(structure.seconds, 2)
    return r


def compare_with(structure, task: PointTask, record: dict) -> None:
    """Enter the exact number of conditions into a record; a note if the computed number differs."""
    ranks = structure.ranks(task.conditions) if structure is not None else None
    record["exact"] = None if ranks is None else sum(ranks)
    if ranks is not None and ranks != list(record["conditions"].values()):
        record.setdefault("notes", []).append(f"the computed ranks differ from the exact numbers of conditions {ranks}")


def compute_point(task: PointTask, context: LineContext, settings: PassSettings) -> PointResult:
    """Transport, loop matrix, class census and conditions at one point.  Call it inside
    `precision(settings.dps)`."""
    start = time.time()
    s, tr = settings, context.transporter
    found = _apparent_point(task, context, start)
    if found is not None:
        return found
    route = _route(task, _obstacles(task, context), float(s.rho))
    local, refused = _local(task, context, route, s, start) if options.local else (None, None)
    if local is not None:
        return local
    norm = LocalNormalisation(task.factors, route) if task.factors else None
    first = not (options.lazy or options.adjoint)
    path = tr.propagate(route.path) if first else None
    nopole = any(resolve(c).nopole for c in task.conditions)
    loop = tr.loop(route.target, route.loop[0], s.pmax if nopole else 0, factors=norm.roots if norm else None)
    M = loop.M if norm is None else norm.loop_matrix(loop.M)
    cen = census(M, s.eps, amax=s.amax, dmax=s.dmax, dps=s.dps, adenom=s.adenom, err=loop.err)
    unconfirmed = _confirm(cen, task, context, s)
    blocks = condition_blocks(cen, path.T if first else None, task.conditions, task.label,
                              meta={"point": task.index, "line": task.line, "t": task.t},
                              laurent=loop.moments if nopole else None, dps=s.dps)
    determinant, how = tr.det_error(route.loop, loop.M), None
    if first:
        transport_error = path.error
    else:
        path, transport_error, how = _transport(blocks, task, context, route, s)
    if path is not None:
        determinant = max(determinant, tr.det_error(path.path, path.T))
    context.to_original(blocks)
    names = [b.label[len(task.label) + 1:] for b in blocks]
    table = cen.table()
    record = {"index": task.index, "line": task.line, "t": task.t, "classes": table,
              "conditions": {name: b.rank for name, b in zip(names, blocks)},
              "poles": {name: {"order": b.meta["pole_order"], "sv_log10": b.meta.get("pole_sv_log10", [])}
                        for name, b in zip(names, blocks) if "pole_order" in b.meta},
              "path": route_record(route, task),
              "errors": {k: f"{x:.1e}" for k, x in (
                  ("transport", transport_error), ("loop", cen.noise), ("eigenvalues", cen.mu_error),
                  ("projectors", cen.closure_error), ("traces", cen.trace_error), ("determinant", determinant))},
              "trace_error": f"{cen.trace_error:.1e}", "seconds": round(time.time() - start, 2)}
    if how:
        record["transport"] = how
    if norm is not None:
        record["normalised_masters"] = sorted(task.factors)
    _notes(task, table, record, ([f"local series not used: {refused}"] if refused else []) + unconfirmed)
    return PointResult(blocks, record)


def _confirm(cen, task: PointTask, context: LineContext, s: PassSettings) -> list:
    """The census of a loop matrix is made at one eps, where an exponent can be equal to a label that is not its own.
    If the equation is known at a second eps (option labels, unica.exact), the classes must be those read there:
    CensusError otherwise.  Returns notes for the record (a point that could not be compared)."""
    de = context.transporter.de
    if not options.labels or de.meta.get("_generic") is None:
        return []
    if task.factors:
        return ["normalised masters: the classes of this point were not compared with the second eps"]
    if not hasattr(context, "local_analysis"):
        from .exact import LocalAnalysis
        context.local_analysis = LocalAnalysis(de, s.eps, s.amax, s.dmax, s.adenom)
    labels, why = context.local_analysis.confirmed_classes(task.target)
    if why:
        raise CensusError(f"point {task.t} of line {task.line}: the exponent classes cannot be confirmed at a second value "
                          f"of eps ({why}).  The classes read from the loop matrix at eps = {s.eps} alone, "
                          f"{format_classes(cen.table())}, are not used.  Enlarge classes.amax / dmax if the exponents are "
                          f"b + f + a eps with larger a or other f; speed labels=0 switches this test off")
    if labels is None:
        return ["the classes of this point could not be read at the second eps (exact analysis not applicable); "
                "they are those of the loop matrix at the eps of the run"]
    seen = {(Fraction(c.a), Fraction(c.f)): c.mult for c in cen.classes}
    if seen != {(Fraction(a), Fraction(f)): m for (a, f), m in labels.items()}:
        from .exact import _show
        raise CensusError(f"point {task.t} of line {task.line}: the loop matrix at eps = {s.eps} gives the classes "
                          f"{format_classes(cen.table())}, the equation at the second eps gives {_show(labels)}.  The exponents "
                          f"are not b + f + a eps with the same a, f at both values, or eps = {s.eps} confuses two labels; "
                          f"choose another eps (e.g. -1/1009)")
    return []


def _notes(task: PointTask, table, record: dict, notes: list) -> None:
    if any(resolve(c).finite_eps_negative for c in task.conditions):
        fractional = [c for c in table if c["a"] == 0 and c["f"] != "0"]
        if fractional:
            record["excluded_fractional"] = fractional
            notes.append(f"the exponent condition excluded the fractional powers {format_classes(fractional)}; if a master is "
                         "normalised with a root that vanishes or diverges here, declare it (key 'normalisation')")
        if task.target != "inf" and task.target.imag != 0:
            notes.append("the exponent condition was requested at a complex point; the argument for it covers real points")
    if notes:
        record["notes"] = notes


def _local(task: PointTask, context: LineContext, route, s: PassSettings, start: float):
    """(the result with the condition rows from the local series (unica.local), None), or (None, reason) if they are
    not available or not precise enough; then the loop is computed."""
    from .local import LocalError, local_rows
    try:
        found = local_rows(task, context, route, s)
        if found is None:
            return None, None
        blocks, path, info = found
        if info["error"] > 10.0 ** (-s.dps - 1):
            return None, f"local series known to 10^{math.log10(info['error']):.1f} only"
        _, error, how = _transport(blocks, task, context, replace(route, path=path), s)
        context.to_original(blocks)
        how = f"local series ({info['orders']} orders), then {how or 'the full matrix'}"
    except (LocalError, KernelError, ValueError, ZeroDivisionError) as e:
        return None, str(e)[:200]
    names = [b.label[len(task.label) + 1:] for b in blocks]
    record = {"index": task.index, "line": task.line, "t": task.t, "classes": info["classes"],
              "conditions": {name: b.rank for name, b in zip(names, blocks)},
              "poles": {name: {"order": b.meta["pole_order"], "sv_log10": []} for name, b in zip(names, blocks) if "pole_order" in b.meta},
              "path": route_record(route, task), "errors": {"transport": f"{error:.1e}", "local series": f"{info['error']:.1e}"},
              "trace_error": "0", "seconds": round(time.time() - start, 2), "transport": how}
    _notes(task, info["classes"], record, [])
    return PointResult(blocks, record), None


def _transport(blocks, task: PointTask, context: LineContext, route, s: PassSettings):
    """Conditions on I(p), p = the start of the loop, to conditions on I(0): (Propagator or None, error estimate,
    what was done).  Rows are transported with the adjoint equation if that is cheaper than the full matrix;
    without conditions there is no transport (option lazy)."""
    tr = context.transporter
    todo = [b for b in blocks if b.rank]
    if not todo and options.lazy:
        return None, 0.0, "none: no condition"
    rows, why = sum(b.rank for b in todo), None
    if todo and options.adjoint and context.rows is not None:
        try:
            C, path = acb_mat([x for b in todo for x in b.matrix.tolist()]), _path_for_rows(task, context, route, s)
            if options.adjoint == 1 and context.rows.work(C, path) >= tr.work(route.path):
                why = "full matrix (less work than rows)"
            else:
                r = context.rows.rows(C, path)
                if r[1] <= 10.0 ** (-s.dps - 1):
                    X = r[0].tolist()
                    for b in todo:
                        b.matrix, X = acb_mat(X[:b.rank]), X[b.rank:]
                    return None, r[1], f"{rows} rows in {r[2]} steps"
                why = f"full matrix; rows known to 10^{math.log10(r[1]):.1f} only"
        except (KernelError, ValueError) as e:
            why = f"full matrix; rows refused: {str(e)[:200]}"
    path = tr.propagate(route.path)
    for b in todo:
        b.matrix = (b.matrix * path.T).mid()
    return path, path.error, why


def _path_for_rows(task, context, route, s) -> list:
    """The path with a small detour around every apparent point on it: the solutions are analytic there, so
    the side does not matter, but the adjoint equation is solved from expansion points that must keep away."""
    tr = context.transporter
    path = tr.simplify(route.path)
    if not tr.apparent:
        return path
    out = [complex(path[0])]
    for a, b in zip(path[:-1], path[1:]):
        a, b = complex(a), complex(b)
        L, u = abs(b - a), (b - a) / abs(b - a)
        near = []
        for z in tr.apparent:
            x = (z - a) / u
            r = 0.4 * min([abs(z - w) for w in (*tr.true, *tr.apparent) if w != z] + [abs(z - a), abs(z - b)])
            if abs(x.imag) < 0.3 * r and 0 < x.real < L:
                near.append((x.real, z, r))
        for _, z, r in sorted(near, key=lambda v: v[0]):
            out += [z - r * u, z + 1j * r * u, z + r * u]
        out.append(b)
    return out


def route_record(route, task: PointTask) -> dict:
    """The path that was used: the requested side with the reason given for it, and
    Route.record() with the singular points passed and the side actually taken at each."""
    return {"side": task.side, "side_reason": task.side_reason, **route.record()}


def format_classes(table) -> str:
    return " ".join(f"(a={c['a']},f={c['f']})x{c['mult']}" + (f"[log{c['logs']}]" if c["logs"] else "")
                    for c in table)
