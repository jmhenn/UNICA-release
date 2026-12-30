"""Reading differential equations and restricting them to lines.

A DESystem holds a system  d I = sum_v A_v(x) dx_v I  as parsed expression trees, either in
connection form (one matrix per variable) or in dlog form (letters and constant matrices).
Nothing is expanded symbolically: `restrict` evaluates the trees on a line x = x0 + t dir
with exact rational-function arithmetic and returns a LineDE.

Accepted sources (see docs/input_format.md):
  * JSON  {"vars": [...], "A": {var: [[expr]]}}                 connection form
          {"var": "t", "A": [[expr]]}                            a line DE (one variable)
          {"vars": [...], "letters": [...], "matrices": [...]}   prefactor * sum_j M_j dlog(letter_j)
  * Mathematica text holding  {var -> matrix, ...},  a list of matrices (variables given
    by the caller) or one matrix.
  * a record of a data collection with an inventory.json (load_system).
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import flint
from flint import fmpq, fmpq_poly

from .de import LineDE, line_de_from_rat
from .expr import Dual, Rat, ExprError, ZeroDenominator, evaluate, parse, parse_file_text, symbols, to_fmpq, denominators

__all__ = ["DESystem", "load_de", "de_from_dict", "line_de_from_dict", "load_inventory", "load_system"]


def _matrix(tree) -> list:
    if tree[0] != "list" or not tree[1] or any(r[0] != "list" for r in tree[1]):
        raise ExprError("expected a matrix (list of lists)")
    rows = [r[1] for r in tree[1]]
    if any(len(r) != len(rows) for r in rows):
        raise ExprError(f"matrix is not square ({len(rows)} rows)")
    return rows


def _depth(tree) -> int:
    d = 0
    while tree[0] == "list" and tree[1]:
        d, tree = d + 1, tree[1][0]
    return d


@dataclass
class DESystem:
    vars: list
    n: int
    A: dict | None = None             # connection form: var -> N x N trees
    letters: list | None = None       # dlog form: trees
    matrices: list | None = None      #            N x N trees, one per letter
    prefactor: tuple | None = None    #            tree multiplying the dlog sum (default eps)
    masters: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    known_symbols: frozenset | None = field(default=None, repr=False, compare=False)     # see keep_symbols

    # ------------------------------------------------------------------ symbols
    def keep_symbols(self) -> None:
        """Remember the free symbols; for a system whose expressions will not change any more."""
        self.known_symbols = frozenset(self.free_symbols())

    def free_symbols(self) -> set:
        if self.known_symbols is not None:
            return set(self.known_symbols)
        acc = set()
        for M in (list(self.A.values()) if self.A else self.matrices):
            for row in M:
                for e in row:
                    symbols(e, acc)
        for L in self.letters or []:
            symbols(L, acc)
        if self.prefactor:
            symbols(self.prefactor, acc)
        return acc

    def content(self) -> str:
        """Everything that defines the system, before any value is inserted."""
        return repr((self.vars, self.masters, self.n, self.A, self.letters, self.matrices, self.prefactor))

    def close(self) -> None:
        """Nothing to do here; see unica.forks.SplitSystem."""

    def parameters(self) -> list:
        """Symbols other than the variables (eps, d, masses, ...)."""
        return sorted(self.free_symbols() - set(self.vars))

    def _env(self, params: dict | None) -> dict:
        p = {k: to_fmpq(v) for k, v in (params or {}).items()}
        d0 = p.pop("d0", fmpq(4))
        free = self.free_symbols()
        if "d" in free and "d" not in p and "eps" in p:
            p["d"] = d0 - 2 * p["eps"]
        if "d" in p and "eps" in p and p["d"] != d0 - 2 * p["eps"]:
            raise ValueError(f"d = {p['d']} and eps = {p['eps']} contradict d = {d0} - 2 eps "
                             "(the parameter \"d0\" sets the integer part)")
        if "eps" in free and "eps" not in p and "d" in p:
            p["eps"] = (d0 - p["d"]) / 2
        return p

    # ------------------------------------------------------------- restriction
    def _line(self, line: dict | None):
        if line is None:
            if len(self.vars) != 1:
                raise ValueError("a multivariate DE needs a line {x0, dir}")
            return {self.vars[0]: fmpq(0)}, {self.vars[0]: fmpq(1)}
        x0 = {k: to_fmpq(v) for k, v in line.get("x0", {}).items()}
        dr = {k: to_fmpq(v) for k, v in line.get("dir", {}).items()}
        for k in list(x0) + list(dr):
            if k not in self.vars:
                raise ValueError(f"line refers to {k!r}, which is not a variable of the DE {self.vars}")
        for v in self.vars:
            if v not in x0:
                raise ValueError(f"the base point of the line gives no value for {v!r}")
        return x0, {v: dr.get(v, fmpq(0)) for v in self.vars}

    def on_line(self, line: dict | None, params: dict | None = None) -> list:
        """The matrix of dI/dt on the line, as N x N rational functions (Rat or fmpq)."""
        x0, dr = self._line(line)
        env = self._env(params)
        for v in self.vars:
            env[v] = Rat(fmpq_poly([x0[v], dr[v]])) if dr[v] != 0 else x0[v]
        n = self.n
        zero = fmpq(0)
        out = [[zero] * n for _ in range(n)]
        if self.A is not None:
            for v in self.vars:
                if dr[v] == 0:
                    continue
                M = self.A[v]
                for i in range(n):
                    for j in range(n):
                        node = M[i][j]
                        if node[0] == "num" and node[1] == 0:
                            continue
                        out[i][j] = out[i][j] + evaluate(node, env) * dr[v]
            return out
        pre = evaluate(self.prefactor, env) if self.prefactor else fmpq(1)
        for L, M in zip(self.letters, self.matrices):
            val = evaluate(L, env)
            if not isinstance(val, Rat) or val.num.degree() + val.den.degree() == 0:
                continue                                   # constant on this line
            w = val.diff() / val * pre
            for i in range(n):
                for j in range(n):
                    node = M[i][j]
                    if node[0] == "num" and node[1] == 0:
                        continue
                    out[i][j] = out[i][j] + w * evaluate(node, env)
        return out

    def restrict(self, line: dict | None = None, params: dict | None = None) -> LineDE:
        """The LineDE on x = x0 + t * dir (t = 0 is the base point).  The base point must be
        regular for the full DE, also for the variables that are constant on the line."""
        env = self._env(params)
        meta = dict(self.meta)
        meta["params"] = {k: str(v) for k, v in env.items()}
        if line is not None:
            x0, dr = self._line(line)
            self.check_regular(x0, params)
            meta["line"] = {"x0": {k: str(v) for k, v in x0.items()}, "dir": {k: str(v) for k, v in dr.items()}}
        return line_de_from_rat(self.on_line(line, params), self.masters, meta)

    # ------------------------------------------------------------------ checks
    def at(self, point: dict, params: dict | None = None) -> dict:
        """Exact values {var: fmpq_mat} of the connection matrices at a point."""
        if self.A is None:
            raise ValueError("at() needs the connection form")
        env = self._env(params)
        env.update({k: to_fmpq(v) for k, v in point.items()})
        return {v: flint.fmpq_mat([[evaluate(e, env) for e in row] for row in self.A[v]]) for v in self.vars}

    def check_regular(self, point: dict, params: dict | None = None) -> None:
        """Raise if a denominator of any matrix (dlog form: a letter) vanishes at the point.
        A factor that cancels between terms counts, too: the point is then refused although
        the DE may be regular there."""
        env = self._env(params)
        env.update({k: to_fmpq(v) for k, v in point.items()})
        where = "{" + ", ".join(f"{v} = {env[v]}" for v in self.vars) + "}"
        if self.A is None:
            for k, L in enumerate(self.letters):
                if evaluate(L, env) == 0:
                    raise ValueError(f"the point {where} lies on the singular locus of the DE: letter number {k + 1} vanishes")
            return
        for k, v in enumerate(self.vars):
            for i, row in enumerate(self.A[v]):
                for j, e in enumerate(row):
                    try:
                        evaluate(e, env)
                    except ZeroDenominator:
                        error = ValueError(f"the point {where} lies on the singular locus of the DE: a denominator of "
                                           f"entry ({i + 1}, {j + 1}) of the matrix for {v} vanishes")
                        error.entry = (k, i, j)
                        raise error from None

    def _with_derivatives(self, pt: dict, params: dict | None):
        """(A, dA) at a point: A[j] and dA[(i, j)] = d_i A_j as exact matrices."""
        env = self._env(params)
        n = self.n
        x = {v: Dual(pt[v]) for v in self.vars}
        A, dA = {}, {}
        if self.A is None:                                    # dlog form with constant matrices: d(dlog) = 0
            const = dict(env)
            try:
                pre = evaluate(self.prefactor, const) if self.prefactor else fmpq(1)
                mats = [flint.fmpq_mat([[evaluate(e, const) for e in row] for row in M]) for M in self.matrices]
            except ZeroDenominator:
                raise
            except ExprError as e:
                raise ValueError(f"check_flat: the matrices of a dlog form must not depend on the variables ({e})") from None
            for i in self.vars:
                acc = flint.fmpq_mat(n, n)
                for L, M in zip(self.letters, mats):
                    val = evaluate(L, {**env, **x, i: Dual(pt[i], 1)})
                    if isinstance(val, Dual):
                        if val.a == 0:
                            raise ZeroDenominator("letter vanishes")
                        acc = acc + M * (pre * val.b / val.a)
                A[i] = acc
                for j in self.vars:
                    dA[(i, j)] = flint.fmpq_mat(n, n)
            return A, dA
        for i in self.vars:
            e_i = {**env, **x, i: Dual(pt[i], 1)}
            for j in self.vars:
                if j == i:
                    continue
                vals = [[evaluate(e, e_i) for e in row] for row in self.A[j]]
                dA[(i, j)] = flint.fmpq_mat([[z.b if isinstance(z, Dual) else fmpq(0) for z in r] for r in vals])
                if j not in A:
                    A[j] = flint.fmpq_mat([[z.a if isinstance(z, Dual) else z for z in r] for r in vals])
        return A, dA

    def check_flat(self, params: dict | None = None, points: int = 1, seed: int = 1) -> dict:
        """Integrability  d_i A_j - d_j A_i + A_j A_i - A_i A_j = 0  at random rational points,
        in exact arithmetic.  Returns {"flat": bool, "points": [...], "failed": [(i, j), ...]}.
        Sampling catches transcription and convention errors."""
        if len(self.vars) < 2:
            return {"flat": True, "points": [], "failed": [], "note": "one variable: nothing to check"}
        rng = random.Random(seed)
        used, failed = [], set()
        for _ in range(points):
            for attempt in range(20):
                pt = {v: to_fmpq(Fraction(rng.randint(-40, 40) * 7 + 3, rng.randint(11, 29))) for v in self.vars}
                try:
                    A, dA = self._with_derivatives(pt, params)
                    break
                except ZeroDenominator:                       # the point lies on the singular locus
                    if attempt == 19:
                        raise
            used.append({k: str(v) for k, v in pt.items()})
            for a, vi in enumerate(self.vars):
                for vj in self.vars[a + 1:]:
                    C = dA[(vi, vj)] - dA[(vj, vi)] + A[vj] * A[vi] - A[vi] * A[vj]
                    if any(x != 0 for x in C.entries()):
                        failed.add((vi, vj))
        return {"flat": not failed, "points": used, "failed": sorted(failed)}

    def require_flat(self, params: dict | None = None, points: int = 1, seed: int = 1) -> dict:
        """check_flat, raising ValueError if the DE is not integrable."""
        r = self.check_flat(params, points, seed)
        if not r["flat"]:
            raise ValueError(f"the DE is not integrable: d_i A_j - d_j A_i + [A_j, A_i] is not zero for {r['failed']} "
                             f"at {r['points']} (wrong entry, order of variables, or convention for d and eps)")
        return r

    def denominator_trees(self) -> list:
        """Distinct sub-expressions occurring as denominators (candidate singular factors)."""
        seen, out = set(), []
        for M in (self.A.values() if self.A else []):
            for row in M:
                for e in row:
                    for d in denominators(e):
                        key = repr(d)
                        if key not in seen:
                            seen.add(key)
                            out.append(d)
        return out


# ------------------------------------------------------------------------ loaders
def _system_from_tree(tree, vars=None, **kw) -> DESystem:
    if tree[0] != "list" or not tree[1]:
        raise ExprError("the file does not hold a list")
    items = tree[1]
    if all(x[0] == "rule" for x in items):                 # {var -> matrix, ...}
        A = {}
        for x in items:
            if x[1][0] != "sym":
                raise ExprError("left-hand side of a rule is not a variable name")
            A[x[1][1]] = _matrix(x[2])
        if vars:
            A = {v: A[v] for v in vars}
    else:
        d = _depth(tree)
        if d == 3:                                         # list of matrices
            if not vars or len(vars) != len(items):
                raise ExprError(f"the file holds {len(items)} matrices: give that many variable names")
            A = {v: _matrix(x) for v, x in zip(vars, items)}
        elif d == 2:
            if not vars or len(vars) != 1:
                raise ExprError("the file holds one matrix: give the name of its variable")
            A = {vars[0]: _matrix(tree)}
        else:
            raise ExprError("unrecognised structure (expected rules, a list of matrices or a matrix)")
    ns = {len(M) for M in A.values()}
    if len(ns) != 1:
        raise ExprError(f"matrices of different sizes: {sorted(ns)}")
    return DESystem(vars=list(A), n=ns.pop(), A=A, **kw)


def _master_names(masters):
    if masters and not isinstance(masters[0], str):
        return ["I(" + ",".join(str(i) for i in m) + ")" for m in masters]
    return list(masters or [])


def de_from_dict(d: dict, vars=None, jobs: int = 1) -> DESystem:
    """Build a DESystem from the JSON forms listed in the module header.  vars selects and orders the variables.
    With jobs > 1 a large system is held by that many processes (unica.forks.SplitSystem; close it after use)."""
    chosen = vars
    masters = _master_names(d.get("masters"))
    meta = {k: d[k] for k in ("family", "convention", "source", "comment") if k in d}

    def mat(M):
        return _matrix(("list", [("list", [parse(str(x)) for x in row]) for row in M]))

    if "letters" in d:
        letters = [parse(str(a)) for a in d["letters"]]
        mats = [mat(M) for M in d["matrices"]]
        if len(mats) != len(letters):
            raise ValueError("number of matrices differs from the number of letters")
        return DESystem(vars=list(d["vars"]), n=len(mats[0]), letters=letters, matrices=mats,
                        prefactor=parse(str(d.get("prefactor", "eps"))), masters=masters, meta=meta)
    A = d["A"]
    if isinstance(A, dict):
        vars = list(d.get("vars") or A.keys())
        vars = [v for v in vars if v in A]
    else:
        vars = [d.get("var", "t")]
        A = {vars[0]: A}
    if "line" in d and len(vars) == 1:
        meta["source_line"] = d["line"]
    if chosen:
        A, vars = {v: A[v] for v in chosen}, list(chosen)
    if jobs > 1:
        from . import forks
        if forks.available() and sum(len(str(x)) for v in vars for row in A[v] for x in row) > forks.LARGE:
            return forks.SplitSystem(A, vars, jobs, masters, meta)
    trees = {v: mat(A[v]) for v in vars}
    return DESystem(vars=vars, n=len(next(iter(trees.values()))), A=trees, masters=masters, meta=meta)


def load_de(path, vars=None, masters=None, jobs: int = 1) -> DESystem:
    """Read a DE file (.json, or Mathematica text).  vars: variable names, needed when the
    file holds bare matrices; for a file of rules it selects and orders the variables."""
    path = Path(path)
    if path.suffix == ".json":
        de = de_from_dict(json.loads(path.read_text()), vars, jobs)
    else:
        de = _system_from_tree(parse_file_text(path.read_text()), vars=vars)
    if masters:
        de.masters = _master_names(masters)
    de.meta["file"] = str(path)
    return de


def line_de_from_dict(d: dict, params: dict | None = None, line: dict | None = None) -> LineDE:
    """Shortcut: de_from_dict(d).restrict(line, params)."""
    params = dict(d.get("params", {}), **(params or {}))
    return de_from_dict(d).restrict(line, params)


# ---------------------------------------------------------------- data collections
def load_inventory(root) -> dict:
    """{record id: record} of a collection with an inventory.json at its root."""
    return {r["id"]: r for r in json.loads((Path(root) / "inventory.json").read_text())}


def load_system(root, record: str, system: str | None = None, vars=None, jobs: int = 1) -> DESystem:
    """Load one system of a data collection (inventory.json and
    families/<record>/<system>/<files>).  Handled matrix keys: a variable name per file,
    "all" (rules or several matrices in one file) and "list" (matrices in coordinate order).
    vars selects the variables; it is required when the record does not determine them."""
    root = Path(root)
    rec = load_inventory(root)[record]
    systems = rec["systems"]
    sysrec = systems[0] if system is None else next(s for s in systems if s["id"] == system)
    base = root / "families" / record / sysrec["id"]
    mats = sysrec["matrices"]
    coords = [c.strip() for c in str(sysrec.get("coordinates", "")).split(",")]
    meta = {"record": record, "system": sysrec["id"], "properties": sysrec.get("properties", ""),
            "notes": rec.get("notes", "")}
    if "all" in mats or "list" in mats:
        f = base / (mats.get("all") or mats["list"])
        tree = parse_file_text(f.read_text()) if f.suffix != ".json" else None
        if tree is None:
            de = de_from_dict(json.loads(f.read_text()), vars, jobs)
        else:
            names = vars
            if not all(x[0] == "rule" for x in tree[1]) and names is None:
                names = coords
            de = _system_from_tree(tree, vars=names)
    elif set(mats) <= {"embedded", "potential", "forms", "kernels", "shared"}:
        raise NotImplementedError(f"matrix storage {sorted(mats)} of {record}/{sysrec['id']} is not supported")
    else:
        names = list(vars or mats)
        A = {}
        for v in names:
            sub = _system_from_tree(parse_file_text((base / mats[v]).read_text()), vars=[v])
            A[v] = sub.A[v]
        de = DESystem(vars=names, n=len(A[names[0]]), A=A)
    de.meta.update(meta)
    return de
