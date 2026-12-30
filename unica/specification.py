"""Reading and checking a specification (docs/input_format.md).

Everything that can be refused before a computation starts is refused here or in
unica.points.prepare_points: unknown keys, lines that do not belong to the same boundary
vector, and values of eps, d or the base point that contradict each other.
"""
from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path

from .de import _frac
from .io import de_from_dict, load_de, load_system
from .speed import configure, options

__all__ = ["load_spec", "check_keys", "load_system_ref", "load_lines", "system_hash", "master_index", "base_point"]

# Allowed at every level: notes for the reader and what the planner records.
_NOTES = {"reason", "comment", "rules", "skipped", "letters", "notes", "why", "side_reason", "side_detail",
          "side_is_a_choice", "direction_test", "missing_letters", "adjacent", "passes"}
_KEYS = {
    "specification": {"eps", "params", "dps", "rho", "verify", "real", "classes", "lines", "known", "checks",
                      "normalisation", "jobs", "min_digits", "count", "check_integrability", "check_regular",
                      "loops", "speed", "scout", "F", "family"},
    "scout": {"need"},
    "verify": {"dps", "rho"},
    "classes": {"amax", "dmax", "adenom", "pmax"},
    "line": {"name", "de", "line", "base", "side", "points", "default_conditions", "default_rows", "normalisation"},
    "restriction to a line": {"x0", "dir", "var"},
    "point": {"t", "conditions", "rows", "side", "sides", "path"},
    "reference to a differential equation": {"collection", "record", "system", "file", "vars", "masters"},
    "differential equation": {"var", "vars", "masters", "A", "letters", "matrices", "prefactor", "line", "family",
                              "convention", "source", "eps", "params"},
}


def check_keys(d: dict, level: str, where: str = "") -> None:
    """Raise if d has a key that is not known at this level (a misspelt key would otherwise
    be ignored).  Keys that begin with an underscore are free for private notes."""
    if not isinstance(d, dict):
        raise ValueError(f"{where or level}: expected an object with keys, not {d!r}")
    bad = [k for k in d if not str(k).startswith("_") and k not in _KEYS[level] and k not in _NOTES]
    if bad:
        raise ValueError(f"{where or level}: unknown key{'s' if len(bad) > 1 else ''} {', '.join(map(repr, bad))}; "
                         f"known: {', '.join(sorted(_KEYS[level]))}")


def check_spec(spec: dict) -> None:
    """Check the keys at all levels."""
    check_keys(spec, "specification")
    for key in ("eps", "lines"):
        if key not in spec:
            raise ValueError(f"the specification has no {key!r}")
    if isinstance(spec.get("verify"), dict):
        check_keys(spec["verify"], "verify")
    check_keys(spec.get("classes", {}), "classes")
    if isinstance(spec.get("scout"), dict):
        check_keys(spec["scout"], "scout")
    for k, L in enumerate(spec["lines"]):
        where = f"line {L.get('name', k + 1) if isinstance(L, dict) else k + 1}"
        check_keys(L, "line", where)
        if "de" not in L:
            raise ValueError(f"{where}: no differential equation (key 'de')")
        if L.get("line") is not None:
            check_keys(L["line"], "restriction to a line", f"{where}, 'line'")
        if isinstance(L["de"], dict):
            inline = "A" in L["de"] or "matrices" in L["de"]
            check_keys(L["de"], "differential equation" if inline else "reference to a differential equation",
                       f"{where}, 'de'")
        for P in L.get("points", []):
            check_keys(P, "point", f"{where}, t = {P.get('t') if isinstance(P, dict) else P}")
            if "t" not in P:
                raise ValueError(f"{where}: a point without 't'")


def load_spec(path) -> dict:
    """Read a specification; file names in it are relative to its directory."""
    path = Path(path)
    spec = json.loads(path.read_text())
    spec["_dir"] = str(path.parent)
    return spec


# --------------------------------------------------------------- differential equations
def load_system_ref(ref, base_dir=".", jobs: int = 1):
    """Resolve the "de" entry of a line: a JSON file name, an inline dict, {"file": ...,
    "vars": [...]} (JSON or Mathematica text) or {"collection": root, "record": ...,
    "system": ..., "vars": [...]}."""
    base = Path(base_dir)
    if isinstance(ref, str) and ref.endswith(".json"):
        data = json.loads((base / ref).read_text())
        system = _with_eps(de_from_dict(data, jobs=jobs), data)
        system.meta["file"] = str(base / ref)
        return system
    if isinstance(ref, str):
        return load_de(base / ref, jobs=jobs)
    if "collection" in ref:
        return load_system(base / ref["collection"], ref["record"], ref.get("system"), vars=ref.get("vars"), jobs=jobs)
    if "file" in ref:
        return load_de(base / ref["file"], vars=ref.get("vars"), masters=ref.get("masters"), jobs=jobs)
    return _with_eps(de_from_dict(ref, jobs=jobs), ref)


def _with_eps(system, data: dict):
    if "eps" in data:                       # value of eps that was inserted when the DE was written
        system.meta["eps"] = str(data["eps"])
    return system


def system_hash(system) -> str:
    """Hash of the content of a DESystem (variables, masters, expressions before any value is
    inserted), independent of the file it came from."""
    return hashlib.sha256(system.content().encode()).hexdigest()


def load_lines(spec: dict) -> tuple[list, list]:
    """([(line entry of the specification, LineDE)], notes).  All lines must belong to the
    same vector I(0): same base point, same masters in the same order.  `notes` lists what
    could not be compared."""
    check_spec(spec)
    configure(spec.get("speed"))
    eps = _frac(spec["eps"])
    params = dict(spec.get("params", {}))
    if "eps" in params and _frac(params["eps"]) != eps:
        raise ValueError(f"params give eps = {params['eps']}, the specification eps = {eps}")
    params["eps"] = spec["eps"]
    systems = {}
    try:
        out, notes = _load_lines(spec, eps, params, systems)
    finally:
        for system in systems.values():
            system.close()
    if not out:
        raise ValueError("the specification has no lines")
    _check_masters(out)
    notes += _check_base_points(out)
    return out, notes


GENERIC_EPS = Fraction(-1, 1000003)     # the second value of eps of the option `labels`


def _load_lines(spec: dict, eps, params: dict, systems: dict) -> tuple[list, list]:
    from .parallel import number_of_jobs
    jobs = number_of_jobs(spec, 1 << 20, 1 << 20) if options.split else 1
    out, hashes, notes = [], {}, []
    for k, L in enumerate(spec["lines"]):
        name = line_name(L, k)
        key = json.dumps(L["de"], sort_keys=True)
        if key not in systems:
            system = systems[key] = load_system_ref(L["de"], spec.get("_dir", "."), jobs)
            hashes[key] = system_hash(system)
            if options.load:
                system.keep_symbols()
            if "eps" in system.meta and _frac(system.meta["eps"]) != eps:
                raise ValueError(f"line {name}: the differential equation is given at eps = {system.meta['eps']}, "
                                 f"the specification has eps = {eps}")
            if "eps" not in system.meta and not {"eps", "d"} & system.free_symbols():
                notes.append(f"line {name}: the differential equation contains neither eps nor d; "
                             f"it is assumed to hold at eps = {eps}")
            if spec.get("check_integrability", True):       # exact, at a random rational point
                system.require_flat(params)
            elif len(system.vars) > 1:
                notes.append(f"line {name}: the integrability of the differential equation was not checked")
        system = systems[key]
        de = system.restrict(L.get("line"), params)
        de.meta["vars"] = list(system.vars)
        de.meta["system_sha256"] = hashes[key]
        if options.labels and "eps" not in system.meta and {"eps", "d"} & system.free_symbols():
            hidden = [k for k in params if k != "d" and k.lower() in ("d", "dim", "dimension")]
            if hidden:
                raise ValueError(f"line {name}: the parameter {hidden[0]} = {params[hidden[0]]} looks like the dimension given as "
                                 f"a number.  The equation is also used at a second value of eps (speed labels), where this "
                                 f"number would be wrong: every dependence on eps must be through the symbols eps or d")
            # not for a file that states an inserted eps: symbols eps that are left in it would give a mixed equation
            other = {k: v for k, v in params.items() if k != "d"}
            de.meta["_generic"] = (GENERIC_EPS, system.restrict(L.get("line"), {**other, "eps": str(GENERIC_EPS)}))
        out.append((L, de))
    return out, notes


def line_name(L: dict, index: int) -> str:
    return str(L.get("name", f"L{index + 1}"))


def _check_masters(lines) -> None:
    first = lines[0][1]
    for k, (L, de) in enumerate(lines):
        name = line_name(L, k)
        if de.masters and len(de.masters) != de.n:
            raise ValueError(f"line {name}: {len(de.masters)} names for {de.n} masters")
        double = sorted({m for m in de.masters if de.masters.count(m) > 1})
        if double:
            raise ValueError(f"line {name}: masters with the same name: {', '.join(double)}")
        if de.n != first.n or list(de.masters) != list(first.masters):
            raise ValueError(f"lines {line_name(lines[0][0], 0)} and {name} do not have the same masters in the same order")


def base_point(L: dict, de) -> dict | None:
    """Base point {variable: exact value as text} of a line, None if it is not known (a
    differential equation in the line parameter itself, without `base`)."""
    declared = L.get("base")
    found = (de.meta.get("line") or de.meta.get("source_line") or {}).get("x0")
    text = lambda d: {str(v): str(_frac(x)) for v, x in d.items()}
    if declared is not None and found is not None and text(declared) != text(found):
        raise ValueError(f"the base point {declared} given for the line is not that of the differential equation, {found}")
    known = declared if declared is not None else found
    return None if known is None else text(known)


def _check_base_points(lines) -> list:
    """All base points must agree exactly.  Returns notes on lines that cannot be compared."""
    known, unknown = [], []
    for k, (L, de) in enumerate(lines):
        x0 = base_point(L, de)
        if x0 is None:
            unknown.append(line_name(L, k))
        else:
            known.append((line_name(L, k), {**{v: str(_frac(x)) for v, x in de.meta.get("params", {}).items()}, **x0}, x0))
    notes = []
    for name, point, x0 in known[1:]:
        first, point0, x00 = known[0]
        for v in sorted(set(x0) | set(x00)):
            if v not in point or v not in point0:
                notes.append(f"lines {first} and {name}: the value of {v} at the base point is known for one of them only")
            elif point[v] != point0[v]:
                raise ValueError(f"lines {first} and {name} have different base points: {v} = {point0[v]} and {point[v]}; "
                                 "all conditions must act on the same vector I(0)")
    if unknown and len(lines) > 1:
        notes.append(f"base point not declared (key 'base') for {', '.join(unknown)}: it is assumed that all lines "
                     "start at the same point")
    return notes


# --------------------------------------------------------------------------- masters
def _is_integer(s) -> bool:
    try:
        int(str(s))
        return True
    except ValueError:
        return False


def master_index(key, masters) -> int:
    """Index of a master given by name or, if no name looks like a number, by index."""
    if str(key) in masters:
        return masters.index(str(key))
    if _is_integer(key) and not any(map(_is_integer, masters)) and 0 <= int(key) < len(masters):
        return int(key)
    raise ValueError(f"no master {key!r}")


def by_master(d: dict | None, masters, what: str) -> dict:
    """{index: value} from {name or index: value}; a master given twice is an error."""
    out = {}
    for key, value in (d or {}).items():
        try:
            i = master_index(key, masters)
        except ValueError as e:
            raise ValueError(f"{what}: {e}") from None
        if i in out:
            raise ValueError(f"{what}: master {masters[i]!r} is given twice")
        out[i] = value
    return out
