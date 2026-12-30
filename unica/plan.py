"""Planning a run: singular locus, lines, paths and conditions.

Three layers, kept apart so that assumptions stay visible.

1. Geometry (no physics).  The singular locus is the set of irreducible denominator
   factors of the DE ("letters").  Lines through a base point are ranked by how well they
   resolve the letters.  The side on which real singular points are passed must correspond
   to m^2 - i0.  It comes from a prescription (signs of the imaginary parts of the variables,
   e.g. s -> s + i0) and, if F or the integral family is given, from the direction test
   (unica.direction).  Side and reason are recorded for every point.
2. Survey (no physics).  The class census at every singular point of every line, with
   nothing imposed: exponent classes, multiplicities, log orders.  This is the evidence
   from which conditions are chosen.
3. Rules.  Conditions per letter (not per point), each with a reason: the exponent
   condition, the analyticity condition, or custom predicates.  The
   planner turns them into a run specification; every line inherits the same rules.

The planner does not decide which conditions hold at a point.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from fractions import Fraction

import flint
from flint import fmpq, fmpq_poly

from .conditions import ALIASES
from .direction import NOT_TESTED, Symanzik, base_point_messages, base_point_test, choose_side, prescribed_side, symanzik_from_config
from .expr import Rat, ExprError, evaluate, parse, to_fmpq
from .io import DESystem
from .paths import BASE_POINT_RULE, default_side, route_to

__all__ = ["Letter", "singular_locus", "analyse_line", "propose_lines", "line_side",
           "survey", "format_survey", "make_spec", "plan_from_config", "LineInfo"]


# ------------------------------------------------------------------ singular locus
@dataclass
class Letter:
    name: str
    tree: tuple = field(repr=False)          # expression tree in the variables
    poly: object = field(repr=False, default=None)   # fmpq_mpoly (None for user letters not polynomial)

    def on_line(self, env) -> fmpq_poly | None:
        """Numerator polynomial in t on a line (None if constant there)."""
        v = evaluate(self.tree, env)
        if not isinstance(v, Rat) or v.num.degree() < 1:
            return None
        return v.num


def _normalise(p):
    """Primitive integer coefficients, positive leading coefficient."""
    cs = p.coeffs()
    den = 1
    for c in cs:
        den = den * int(c.q) // math.gcd(den, int(c.q))
    num = 0
    for c in cs:
        num = math.gcd(num, abs(int(c.p)) * (den // int(c.q)))
    p = p * fmpq(den, num)
    if p.leading_coefficient() < 0:
        p = -p
    return p


def _mpoly_env(system: DESystem, params):
    ctx = flint.fmpq_mpoly_ctx.get(list(system.vars), flint.Ordering.lex)
    env = system._env(params)
    env.update(dict(zip(system.vars, ctx.gens())))
    return env


def singular_locus(system: DESystem, params: dict | None = None, letters=None) -> list[Letter]:
    """Irreducible factors of the denominators of the DE that depend on the variables.

    letters: optional explicit list of expressions (an alphabet); otherwise the factors are
    collected from the denominators as written in the matrices (dlog form: its letters).
    The result is a superset of the true singular locus: a factor may cancel in every
    entry.  analyse_line reports which letters are singular on a given line."""
    env = _mpoly_env(system, params)
    cands = []
    if letters is not None:
        cands = [parse(str(a)) for a in letters]
    elif system.letters is not None:
        cands = list(system.letters)
    else:
        cands = system.denominator_trees()
    found = {}
    for tree in cands:
        try:
            p = evaluate(tree, env)
        except (ExprError, AttributeError, TypeError):
            continue                       # nested fraction: its parts are separate candidates
        if isinstance(p, fmpq) or p.is_constant():
            continue
        _, facs = p.factor()
        for f, _e in facs:
            f = _normalise(f)
            name = str(f).replace("^", "**")
            if name not in found:
                found[name] = Letter(name, parse(name), f)
    return sorted(found.values(), key=lambda L: (L.poly.total_degree(), len(L.name), L.name))


def match_letter(key: str, letters: list[Letter], system: DESystem, params=None) -> Letter | None:
    """Find the letter a user expression refers to (equal up to a constant factor)."""
    for L in letters:
        if L.name == key:
            return L
    try:
        p = _normalise(evaluate(parse(key), _mpoly_env(system, params)))
    except Exception:
        return None
    for L in letters:
        if L.poly is not None and L.poly == p:
            return L
    return None


# ----------------------------------------------------------------------- lines
def _line_env(system: DESystem, line: dict, params):
    x0, dr = system._line(line)
    env = system._env(params)
    for v in system.vars:
        env[v] = Rat(fmpq_poly([x0[v], dr[v]])) if dr[v] != 0 else x0[v]
    return env


def line_side(direction: dict, prescription: dict | None) -> int | None:
    """Side (+1: above, -1: below) on which real singular points must be passed so that
    every variable gets the prescribed sign of its imaginary part.  With t -> t + i*side*0
    on x = x0 + t*dir, Im x_v = side * dir_v * 0.  None: this line cannot realise the
    prescription (two variables ask for opposite sides).  +1 if nothing is prescribed.
    The direction test is not used here; see unica.direction.choose_side."""
    side = prescribed_side(direction, prescription)
    return None if side is None else side or 1


def _mark_adjacent(pts):
    """adjacent = no other real singular point between the base point (t = 0) and this one;
    the default route then reaches it without passing any singularity.  A point that is not
    real is reached through its half plane and is adjacent."""
    real = [p["value"].real for p in pts if p["value"].imag == 0]
    pos = min([x for x in real if x > 0], default=None)
    neg = max([x for x in real if x < 0], default=None)
    for p in pts:
        z = p["value"]
        p["adjacent"] = z.imag != 0 or z.real in (pos, neg)


@dataclass
class LineInfo:
    line: dict
    side: int | None
    points: list                 # {"t": label, "value": complex, "exact": bool, "letters": [names]}
    missing: list                # letters not crossed (constant on the line)
    score: tuple = ()
    side_reason: str = "default"     # configuration, prescription, direction test, Euclidean base point, default, conflict
    side_detail: str = ""
    direction: dict = field(default_factory=lambda: dict(NOT_TESTED))    # result of the direction test
    sides: dict = field(default_factory=dict)       # {label of a real singular point: side}, given by hand

    @property
    def definite(self) -> bool:
        return self.direction["side"] is not None

    @property
    def derived(self) -> bool:
        """The side follows from m^2 - i0: definite direction, or F > 0 at the base point."""
        return self.definite or self.side_reason == "Euclidean base point"

    def side_for(self, value) -> int | None:
        """Side on the way to a point: the side of the line; if that is the rule for a base point
        (unica.paths.default_side), +1 beyond the base point and -1 behind it."""
        return default_side(value) if self.side is not None and self.side_reason in BASE_POINT_RULE else self.side

    def summary(self) -> dict:
        return {"line": self.line, "side": self.side, "side_reason": self.side_reason,
                "side_detail": self.side_detail, "direction_test": self.direction,
                "missing_letters": self.missing,
                "points": [{"t": p["t"], "letters": p["letters"], "adjacent": p.get("adjacent", False)}
                           for p in self.points]}


def _roots(poly: fmpq_poly):
    """Roots of a polynomial as (value, exact or None, monic irreducible factor)."""
    out = []
    _, facs = poly.factor()
    for f, _e in facs:
        f = f / f.leading_coefficient()
        if f.degree() == 1:
            c = f.coeffs()[0]
            r = Fraction(-int(c.p), int(c.q))
            out.append((complex(float(r)), r, f))
        else:
            for z in f.complex_roots():
                z = z[0] if isinstance(z, tuple) else z
                out.append((complex(float(z.real.mid()), float(z.imag.mid())), None, f))
    return out


def letter_points(system: DESystem, letters: list[Letter], line: dict, params=None,
                  prescription=None, symanzik: Symanzik | None = None) -> LineInfo:
    """Where the letters vanish on a line (cheap: the DE itself is not restricted).
    line may contain "side" (+1 | -1) and "sides" ({label of a real point: +1 | -1})."""
    env = _line_env(system, line, params)
    pts, missing = {}, []
    for L in letters:
        p = L.on_line(env)
        if p is None:
            missing.append(L.name)
            continue
        count = {}
        for z, exact, fac in _roots(p):
            key = (str(fac), count.get(str(fac), 0))            # irreducible factor, number of the root
            count[str(fac)] = key[1] + 1
            e = pts.setdefault(key, {"value": z, "exact": exact, "letters": [], "factor": fac})
            e["letters"].append(L.name)
    plist = []
    for e in sorted(pts.values(), key=lambda e: (e["value"].real, e["value"].imag)):
        lab = str(e["exact"]) if e["exact"] is not None else f"{e['value'].real:.12g}{e['value'].imag:+.12g}i"
        plist.append({"t": lab, "value": e["value"], "exact": e["exact"] is not None,
                      "letters": e["letters"], "factor": e["factor"]})
    _mark_adjacent(plist)
    x0, dr = system._line(line)
    info = LineInfo({"x0": {k: str(v) for k, v in x0.items()}, "dir": {k: str(v) for k, v in dr.items()}},
                    None, plist, missing)
    test = symanzik.direction({"x0": x0, "dir": dr}, params) if symanzik else None
    info.side, info.side_reason, info.side_detail = choose_side(dr, prescription, test, line.get("side"))
    if info.side_reason == "default":
        rule = "above the real axis beyond the base point, below it behind"
        if test is not None and test.base == "positive":
            info.side_reason = "Euclidean base point"
            info.side_detail = f"F > 0 at the base point, so m^2 - i0 is {rule}; {info.side_detail}"
        else:
            info.side_detail += (f"; {rule}, which is m^2 - i0 for a Euclidean base point"
                                 + ("" if test is None else f" (F at the base point: {test.base})"))
    if test:
        info.direction = test.as_dict()
    info.sides = {str(k): int(v) for k, v in (line.get("sides") or {}).items()}
    for k, v in info.sides.items():
        if v not in (1, -1):
            raise ValueError(f"sides[{k!r}] must be +1 or -1")
        if info.definite and v != test.side:
            raise ValueError(f"side {v:+d} given at t = {k} contradicts the direction test ({test.status}: "
                             f"m^2 - i0 corresponds to side {test.side:+d})")
    vals = [p["value"] for p in plist]
    base_hit = any(abs(z) < 1e-12 for z in vals)
    sep = min([abs(a - b) for a, b in itertools.combinations(vals + [0j], 2)] or [1.0])
    spread = max([abs(z) for z in vals] or [1.0])
    info.score = (
        0 if (info.side is not None and not base_hit) else 1,          # usable at all
        1 if test is not None and test.side is None else 0,              # direction not definite
        len(missing),                                                    # letters not crossed
        sum(1 for p in plist if len(p["letters"]) > 1),                  # coincident letters
        sum(1 for p in plist if p["value"].imag != 0),                   # complex points
        sum(1 for p in plist if not p["exact"]),                         # irrational points
        -round(sep / spread, 6),                                         # well separated
    )
    return info


def propose_lines(system: DESystem, letters: list[Letter], base: dict, params=None,
                  prescription=None, max_coeff: int = 2, keep: int = 5, directions=None,
                  fixed=(), symanzik: Symanzik | None = None) -> list[LineInfo]:
    """Rank lines through the base point.  Candidate directions are small integer vectors
    (or the given list).  Preference, in this order: the prescription can be realised and
    the base point is regular; the direction test is definite (if F is given); all letters are crossed; no two letters vanish at the same
    point; points are real; points are rational; points are well separated.
    fixed: variables kept at their base value (e.g. masses); letters that depend only on
    them are ignored."""
    vars = system.vars
    if fixed:
        probe = {"x0": base, "dir": {v: (0 if v in fixed else 1 + 7 * k) for k, v in enumerate(vars)}}
        env = _line_env(system, probe, params)
        letters = [L for L in letters if L.on_line(env) is not None]
    if directions is None:
        directions = []
        for vec in itertools.product(range(-max_coeff, max_coeff + 1), repeat=len(vars)):
            nz = [c for c in vec if c]
            if not nz or nz[0] < 0 or math.gcd(*[abs(c) for c in nz]) != 1:
                continue                       # one representative per direction up to sign/scale
            if any(c for v, c in zip(vars, vec) if v in fixed):
                continue
            directions.append(dict(zip(vars, vec)))
    out = []
    for d in directions:
        try:
            out.append(letter_points(system, letters, {"x0": base, "dir": d}, params, prescription, symanzik))
        except ZeroDivisionError:
            continue
    out.sort(key=lambda i: i.score)
    return out[:keep]


def analyse_line(system: DESystem, letters: list[Letter], line: dict, params=None,
                 prescription=None, symanzik: Symanzik | None = None):
    """Restrict the DE to the line and attach letters to its singular points.
    Returns (LineDE, LineInfo).  Singular points of the line DE that no letter explains
    get the label "?"; letters that vanish at a regular point of the line DE are dropped
    there (they cancelled).  A letter belongs to a point if the irreducible factor of the
    point divides the letter on the line (exact)."""
    de = system.restrict(line, params)
    info = letter_points(system, letters, line, params, prescription, symanzik)
    env = _line_env(system, line, params)
    on_line = [(L.name, L.on_line(env)) for L in letters]
    pts = []
    for sp_ in de.singular_points():
        names = [n for n, p in on_line if p is not None and (p % sp_.factor).is_zero()]
        pts.append({"t": sp_.label(), "value": sp_.value, "exact": sp_.exact is not None,
                    "letters": names or ["?"]})
    pts.sort(key=lambda p: (p["value"].real, p["value"].imag))
    _mark_adjacent(pts)
    info.points = pts
    unknown = set(info.sides) - {p["t"] for p in pts if p["value"].imag == 0}
    if unknown:
        raise ValueError(f'"sides" refers to {sorted(unknown)}, not real singular points of the line')
    return de, info


def _require_side(info: LineInfo, k: int):
    if info.side is None:
        raise ValueError(f"line {k + 1} (dir {info.line['dir']}): no admissible side; {info.side_detail}")


# ---------------------------------------------------------------------- survey
def survey(system: DESystem, lines: list[dict], eps, params=None, letters=None, prescription=None,
           dps: int = 30, rho="1/3", classes=None, infinity: bool = True, only=None, log=print,
           symanzik: Symanzik | None = None) -> dict:
    """Class census at every singular point of every line, nothing imposed.
    only: optional {line index (from 0): [t, ...]} restricting the points ("inf" allowed)."""
    from .run import build_conditions
    params = dict(params or {}, eps=str(eps))
    if letters is None:
        letters = singular_locus(system, params)
    spec = {"eps": str(eps), "classes": classes or {}}
    pairs, infos = [], []
    for k, line in enumerate(lines):
        de, info = analyse_line(system, letters, line, params, prescription, symanzik)
        _require_side(info, k)
        pts = [{"t": p["t"], "conditions": [], "side": info.side_for(p["value"]), **_sides_entry(info, p["value"])}
               for p in info.points]
        if infinity:
            pts.append({"t": "inf", "conditions": [], "side": info.side_for("inf"), **_sides_entry(info, "inf")})
        if only is not None:
            pts = [p for p in pts if p["t"] in only.get(k, [])]
        pairs.append(({"name": f"L{k + 1}", "side": info.side, "points": pts}, de))
        infos.append(info)
    _, reps = build_conditions(spec, pairs, dps, Fraction(str(rho)), log=log)
    out = {"letters": [L.name for L in letters], "eps": str(eps), "lines": []}
    it = iter(reps)
    for (L, de), info in zip(pairs, infos):
        entry = {"name": L["name"], **info.summary(), "N": de.n}
        if infinity:
            entry["points"].append({"t": "inf", "letters": ["inf"]})
        entry["points"] = [p for p in entry["points"] if p["t"] in {q["t"] for q in L["points"]}]
        for p in entry["points"]:
            p["classes"] = next(it)["classes"]
        out["lines"].append(entry)
    return out


def format_survey(sv: dict) -> str:
    lines = [f"letters: {', '.join(sv['letters'])}", f"eps = {sv['eps']}"]
    for L in sv["lines"]:
        d = {k: v for k, v in L["line"]["dir"].items() if v != "0"}
        side = "+1 beyond the base point, -1 behind it" if L["side_reason"] in BASE_POINT_RULE else f"{L['side']:+d}"
        lines.append(f"{L['name']}: x0 = {L['line']['x0']}, dir = {d}, side = {side} "
                     f"({L['side_reason']}); direction test: {L['direction_test']['status']}")
        if L["missing_letters"]:
            lines.append(f"   not crossed: {', '.join(L['missing_letters'])}")
        for p in L["points"]:
            cls = " ".join(f"(a={c['a']},f={c['f']})x{c['mult']}" + (f"[log{c['logs']}]" if c["logs"] else "")
                           for c in p["classes"])
            lines.append(f"   t = {p['t']:<12} {' & '.join(p['letters']):<28} {cls}")
    return "\n".join(lines)


# ----------------------------------------------------------------------- rules
def _exponent(conditions) -> bool:
    """One of the two forms of the exponent condition is among the conditions."""
    return any(n in ("exponent", "exponent_no_pole") for n in _names(conditions))


def _names(conditions) -> list:
    """Present names of the named conditions in a list."""
    return [ALIASES.get(c, c) for c in conditions if isinstance(c, str)]


def _rule(key: str, r) -> tuple[list, str, bool]:
    """(conditions, reason, adjacent_only) of a rule; refuses conditions that cannot hold there."""
    if isinstance(r, dict):
        if "conditions" in r and "rows" in r:
            raise ValueError(f'rule for {key!r}: give "conditions" or "rows", not both')
        cond, reason, adj = r.get("conditions", r.get("rows", [])), r.get("reason", ""), bool(r.get("adjacent_only", False))
    else:
        cond, reason, adj = r, "", False
    if isinstance(cond, str):
        raise ValueError(f"rule for {key!r}: the conditions must be a list")
    cond = list(cond)
    if key == "inf" and _exponent(cond):
        raise ValueError('rule for "inf": the exponent condition does not hold at infinity')
    if key == "default" and "analyticity" in _names(cond):
        raise ValueError('rule "default": the analyticity condition is false at thresholds and '
                         "cannot be a default; give it per letter, with a reason")
    return cond, reason, adj


def _passes(info: LineInfo, value) -> list:
    """Points of the line that the default route to `value` (complex or "inf") passes, in order."""
    if value != "inf" and value.imag != 0:
        return []
    u = 1.0 if value == "inf" or value.real > 0 else -1.0
    end = math.inf if value == "inf" else abs(value.real)
    return sorted([p for p in info.points if p["value"].imag == 0 and 0 < p["value"].real * u < end],
                  key=lambda p: p["value"].real * u)


def _sides_entry(info: LineInfo, value) -> dict:
    """{"sides": {index of the intermediate point: side}} where sides were given by hand."""
    ov = {str(i): info.sides[p["t"]] for i, p in enumerate(_passes(info, value)) if p["t"] in info.sides}
    return {"sides": ov} if ov else {}


def _point_record(info: LineInfo, value, rho: float) -> dict:
    """Side at a point of the specification, why, and the real singular points passed on the
    way (from the route that the run will take)."""
    over = _sides_entry(info, value)
    side = info.side_for(value)
    route = route_to(value, [p["value"] for p in info.points], side=side, rho=rho,
                     sides={int(k): v for k, v in over.get("sides", {}).items()} or None)
    passes = []
    for p, q in zip(_passes(info, value), route.record()["passed"], strict=True):
        if complex(*q["t"]) != p["value"]:
            raise RuntimeError("internal error: planner and route disagree on the points passed")
        passes.append({"t": p["t"], "side": q["side"],
                       "reason": "configuration" if p["t"] in info.sides else info.side_reason})
    rec = {"side": side, "side_reason": info.side_reason, "adjacent": route.adjacent, "passes": passes, **over}
    if passes and not info.derived:
        rec["side_is_a_choice"] = True
    return rec


def make_spec(system: DESystem, de_ref, lines: list[dict], rules: dict, eps, params=None,
              letters=None, prescription=None, known=None, checks=None, symanzik: Symanzik | None = None,
              **settings) -> dict:
    """Turn rules per letter into a run specification.

    rules: {letter expression | "inf" | "?" | "default": conditions}  where conditions is a list
           (see docs/input_format.md) or {"conditions": [...], "reason": "...",
           "adjacent_only": bool}; "rows" is an alternative key.
           adjacent_only: apply the rule only at points reached from the base point without
           passing another singular point (first point in each direction of the line).
           "default" applies to every finite singular point without a rule of its own, not to
           infinity; the exponent condition as a default is not applied at complex points.
    de_ref: how the runner finds the DE (a file name, or {"file": ..., "vars": [...]} or
            {"collection": root, "record": ..., "system": ...}).
    lines: {"x0", "dir"} and optionally "side", "sides" (see letter_points).
    A point where two letters vanish together gets conditions only if every letter there
    has the same rule; otherwise it is left free.  Every point that loses conditions in this
    way, or by adjacent_only, is listed under "skipped".
    For every point the side, its reason and the real singular points passed are written
    ("side", "side_reason", "adjacent", "passes")."""
    params = dict(params or {})
    lp = dict(params, eps=str(eps))
    if letters is None:
        letters = singular_locus(system, lp)
    by_letter, default = {"inf": ([], "", False)}, _rule("default", rules.get("default", []))
    for key, r in rules.items():
        if key == "default":
            continue
        if key in ("inf", "?"):
            by_letter[key] = _rule(key, r)
            continue
        L = match_letter(key, letters, system, lp)
        if L is None:
            raise ValueError(f"rule for {key!r}: no such letter (letters: {[x.name for x in letters]})")
        by_letter[L.name] = _rule(key, r)
    shown = {k: v for k, v in {**by_letter, "default": default}.items() if k in rules or k not in ("inf", "default")}
    spec = {"eps": str(eps), "params": {k: str(v) for k, v in params.items()}, **settings,
            "rules": {k: {"conditions": v[0], "reason": v[1], "adjacent_only": v[2]} for k, v in shown.items()},
            "lines": [], "skipped": [], "notes": []}
    rho = float(Fraction(str(settings.get("rho", "1/3"))))
    for k, line in enumerate(lines):
        _, info = analyse_line(system, letters, line, lp, prescription, symanzik)
        _require_side(info, k)
        name = f"L{k + 1}"
        pts = []
        for p in info.points + [{"t": "inf", "value": "inf", "letters": ["inf"], "adjacent": not _passes(info, "inf")}]:
            rs = [by_letter.get(n, default) for n in p["letters"]]
            if p["t"] != "inf" and p["value"].imag != 0:
                if any(_exponent(r[0]) for r in rs if r is default):
                    spec["skipped"].append({"line": name, "t": p["t"], "letters": p["letters"], "why":
                                            "complex point: the exponent condition is derived for real points only and "
                                            "is not applied there by default"})
                    continue
                if any(_exponent(r[0]) for r in rs):
                    spec["notes"].append(f"{name}: the exponent condition is imposed at the complex point t = {p['t']} by an explicit "
                                         "rule; the derivation covers real points only")
            dropped = any(cond and adj and not p["adjacent"] for cond, _, adj in rs)
            rs = [[] if adj and not p["adjacent"] else cond for cond, _, adj in rs]
            if any(sorted(map(repr, c)) != sorted(map(repr, rs[0])) for c in rs) or dropped:
                why = ("letters with different rules coincide" if any(rs) else
                       "adjacent_only: another singular point lies between the base point and this point")
                spec["skipped"].append({"line": name, "t": p["t"], "letters": p["letters"], "why": why})
                continue
            if rs[0]:
                pts.append({"t": p["t"], "conditions": rs[0], "letters": p["letters"],
                            **_point_record(info, p["value"], rho)})
        chosen = [p["t"] for p in pts if p.get("side_is_a_choice")]
        if chosen:
            spec["notes"].append(f"{name}: direction test {info.direction['status']}; the side taken on the way to "
                                 f"t = {', '.join(chosen)} is a choice ({info.side_reason}), not derived from m^2 - i0")
        spec["lines"].append({"name": name, "de": de_ref, "line": info.line, "side": info.side,
                              "side_reason": info.side_reason, "side_detail": info.side_detail,
                              "direction_test": info.direction, "points": pts})
    if known:
        spec["known"] = known
    if checks:
        spec["checks"] = checks
    return spec


# ---------------------------------------------------------------- configuration
def plan_from_config(cfg: dict, base_dir=".", do_survey: bool = False, log=print) -> dict:
    """Planner driven by one configuration (see docs/input_format.md).

    Keys: de (reference as in a specification), eps, params, base (base point), fixed
    (variables kept at the base value), prescription ({variable: +1 | -1}), lines (a number:
    how many proposed lines to use; or a list of {"dir": {...}} / {"x0": ..., "dir": ...},
    optionally with "side" and "sides"), letters (optional alphabet), F or family (optional,
    for the direction test and the test of the base point; copied into the specification), rules, known, checks,
    and run settings (dps, rho, verify, real, classes).  Returns {"geometry": ..., "warnings": [...] (base
    point not Euclidean), "survey": ... (if asked), "spec": ...}."""
    from .run import load_system_ref
    system = load_system_ref(cfg["de"], base_dir)
    eps = cfg["eps"]
    params = dict(cfg.get("params", {}))
    lp = dict(params, eps=str(eps))
    letters = singular_locus(system, lp, cfg.get("letters"))
    pres = cfg.get("prescription")
    sy = symanzik_from_config(cfg, list(system.vars) + [k for k in params if k not in system.vars])
    want = cfg.get("lines", 2)
    warnings, notices = [], []
    for x0 in [cfg["base"]] if isinstance(want, int) else [L.get("x0", cfg.get("base")) for L in want]:
        found = base_point_messages(base_point_test(cfg, x0, params), bool(cfg.get("real", False)))
        warnings += [x for x in found[0] if x not in warnings]
        notices += [x for x in found[1] if x not in notices]
    for x in warnings:                                  # before the lines are looked for, which can fail
        log(f"warning: {x}")
    for x in notices:
        log(f"note: {x}")
    if isinstance(want, int):
        props = propose_lines(system, letters, cfg["base"], lp, pres, fixed=cfg.get("fixed", ()),
                              max_coeff=int(cfg.get("max_coeff", 2)), keep=want, symanzik=sy)
        why = props[0].side_detail if props else "no direction"
        props = [i for i in props if i.score[0] == 0]
        if not props and want > 0:
            raise ValueError(f"no usable line through the base point: it is singular, or no side is admissible ({why})")
        lines = [i.line for i in props]
    else:
        lines = [{**L, "x0": L.get("x0", cfg.get("base"))} for L in want]
    geometry = {"letters": [L.name for L in letters], "lines": []}
    for line in lines:
        _, info = analyse_line(system, letters, line, lp, pres, sy)
        geometry["lines"].append(info.summary())
    out = {"geometry": geometry, "warnings": warnings}
    settings = {k: cfg[k] for k in ("dps", "rho", "verify", "real", "classes", "F", "family") if k in cfg}
    if do_survey:
        out["survey"] = survey(system, lines, eps, params, letters, pres, dps=int(cfg.get("survey_dps", 30)),
                               classes=cfg.get("classes"), log=log, symanzik=sy)
    out["spec"] = make_spec(system, cfg["de"], lines, cfg.get("rules", {}), eps, params, letters, pres,
                            known=cfg.get("known"), checks=cfg.get("checks"), symanzik=sy, **settings)
    return out
