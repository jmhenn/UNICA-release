"""Values of the master integrals at other points, from the boundary vector at the base point.

The solution is continued along straight segments in the space of variables,
base -> (via points) -> target.  On each segment the DE is restricted to the line
x = a + t (b - a), 0 <= t <= 1.  Real singular points between the ends are passed on the
side that corresponds to m^2 - i0.  It comes from the side given for the target, from the
prescription (signs of the imaginary parts of the variables) or from the direction test
(unica.direction, if F or the integral family is given); see unica.direction.choose_side.  If
none of them fixes the side of a segment that passes a singular point, or if they contradict
each other, an error is raised: add a via point so that each segment has one side.

The boundary vector is matched to the masters by name.  If it comes from a result file, eps,
parameters and base point must agree and the status of the run must be "verified" (with
"unverified" a warning is given; other values are refused unless "force" is set).

Two passes (dps, rho) and (dps + 15, rho / 2) are compared; the agreement measures the
transport error only.  The accuracy of the boundary vector is that of the run it came from.
"""
from __future__ import annotations

import json
import re
from fractions import Fraction
from pathlib import Path

import mpmath as mp
from flint import acb, acb_mat

from .de import SingularPoint
from .expr import to_fmpq
from .direction import choose_side, symanzik_from_config
from .paths import path_to_regular
from .transport import Transporter, precision

__all__ = ["evaluate_at", "eval_from_config", "check_result", "parse_complex"]

_CPLX = re.compile(r"^([+-]?[0-9.]+(?:e[+-]?[0-9]+)?)(?:([+-][0-9.]+(?:e[+-]?[0-9]+)?)j)?$")


def parse_complex(s) -> tuple[str, str]:
    """(real, imaginary) decimal strings from '1.5', '(1.5 + 2.0e-3j)' or [re, im]."""
    if isinstance(s, (list, tuple)):
        return str(s[0]), str(s[1])
    t = str(s).strip().strip("()").replace(" ", "").lower()
    m = _CPLX.match(t)
    if not m:
        if t.endswith("j") and _CPLX.match(t[:-1]):
            return "0", t[:-1]
        raise ValueError(f"cannot read the number {s!r}")
    return m.group(1), m.group(2) or "0"


def _by_name(values: dict, masters: list, named: bool) -> list:
    """The values in the order of `masters`.  The keys must be exactly the names of the masters
    or exactly the indices 0 ... n-1."""
    keys, n = {str(k): v for k, v in values.items()}, len(masters)
    if len(set(masters)) != n:
        raise ValueError(f"master names are not unique: {sorted({m for m in masters if masters.count(m) > 1})}")
    for names in ([masters] if named else []) + [[str(i) for i in range(n)]]:
        if set(keys) == set(names):
            return [keys[m] for m in names]
    if not named:
        raise ValueError(f"the DE gives no names for its masters, so the values {sorted(keys)} cannot be matched: "
                         f"add the names to the DE, or use the indices 0 ... {n - 1}")
    raise ValueError(f"the values do not match the masters of the DE: missing {sorted(set(masters) - set(keys))}, "
                     f"unknown {sorted(set(keys) - set(masters))}")


def check_result(r: dict, eps, base: dict, params: dict, variables, force: bool = False, log=print) -> dict:
    """The values {master: number} of a result file of `unica run`, after checking that it
    belongs to this evaluation: status, eps, base point and parameters.
    force: accept a failed or incomplete run; the other checks stay."""
    status = r.get("status")
    why = "; ".join(map(str, r.get("status_reasons") or r.get("reasons") or [])) or "no reason given"
    values = r.get("values")
    if status is None:
        log("  warning: the result file has no status: whether the run was verified is not known")
    elif status == "unverified":
        log(f"  warning: the values were not verified by a second pass ({why})")
    elif status != "verified":
        if not force:
            raise ValueError(f"the run that produced these values has the status {status!r} ({why}); set \"force\" to use them anyway")
        log(f"  warning: values of a run with the status {status!r} are used ({why})")
        values = values or r.get("rejected_values")
    if not values:
        raise ValueError("the result file holds no values")
    if "eps" not in r:
        raise ValueError("the result file does not give eps")
    if to_fmpq(str(r["eps"])) != to_fmpq(str(eps)):
        raise ValueError(f"the values belong to eps = {r['eps']}, not to eps = {eps}")
    for what, mine, keys in (("base", base, variables), ("params", params, None)):
        theirs = r.get(what)
        if theirs is None:
            log(f"  warning: the result file does not give {what!r}: not compared")
            continue
        for k in keys if keys is not None else sorted((set(theirs) | set(mine)) - {"eps"}):
            if k not in theirs or k not in mine:
                raise ValueError(f"{what}: {k!r} is given only on one side (result {theirs}, evaluation {mine})")
            if to_fmpq(str(theirs[k])) != to_fmpq(str(mine[k])):
                raise ValueError(f"{what}: the values belong to {k} = {theirs[k]}, not to {k} = {mine[k]}")
    names = [str(m) for m in r.get("masters", values)]
    if len(set(names)) != len(names) or set(names) != set(map(str, values)):
        raise ValueError("the result file is inconsistent: `masters` and the keys of `values` differ")
    return values


def _segment(system, a: dict, b: dict, lp: dict, given, prescription, rho: float, symanzik=None):
    """(LineDE, singular points, vertices, record) for the segment a -> b; None if a = b."""
    dr = {v: to_fmpq(b[v]) - to_fmpq(a[v]) for v in system.vars}
    if all(d == 0 for d in dr.values()):
        return None
    line = {"x0": a, "dir": dr}
    de = system.restrict(line, lp)
    pts = de.singular_points()
    test = symanzik.direction(line, lp) if symanzik else None
    side, reason, detail = choose_side(dr, prescription, test, given)
    crossed = [p for p in pts if p.is_real and 0 < p.value.real < 1]
    if crossed and (side is None or reason == "default"):
        why = detail if side is None else "neither a prescription nor a side fixes the way around them"
        raise ValueError(f"segment {a} -> {b} passes singular points at t = {[p.label() for p in crossed]}, but {why}: "
                         "add a via point, or give a prescription or a side")
    label = {p.value: p.label() for p in pts}
    try:
        verts, passed = path_to_regular(1.0, [p.value for p in pts], side or 1, None, rho)
    except ValueError as e:
        raise ValueError(f"segment {a} -> {b}: {e}") from None
    rec = {"from": a, "to": b, "side": side if crossed else None, "side_reason": reason if crossed else "no singular point passed",
           "direction_test": test.status if test else "not tested",
           "passed": [label[complex(*p["t"])] for p in passed]}
    return de, pts, verts, rec


def evaluate_at(system, values: dict | list, base: dict, targets: list, eps, params=None,
                prescription=None, dps: int = 30, rho="1/3", verify: bool = True, log=print, symanzik=None) -> dict:
    """values: boundary vector at `base` (list in master order, or {master: number}).
    targets: [{"point": {...}, "via": [{...}, ...], "side": +1|-1, "name": ...}].
    A variable missing in a point keeps its base value.
    symanzik: optional F of the family (unica.direction) for the direction test."""
    lp = dict(params or {}, eps=str(eps))
    masters = system.masters or [str(i) for i in range(system.n)]
    if isinstance(values, dict):
        values = _by_name(values, masters, bool(system.masters))
    if len(values) != system.n:
        raise ValueError(f"{len(values)} values for {system.n} masters")
    for tg in targets:
        for p in [tg["point"]] + list(tg.get("via", [])):
            unknown = sorted(set(p) - set(system.vars))
            if unknown:
                raise ValueError(f"target {tg['point']}: {unknown} are not variables of the DE {system.vars}")
    vals = [parse_complex(v) for v in values]
    full = lambda p: {v: str(p.get(v, base[v])) for v in system.vars}

    def one_pass(dps_, rho_):
        out = []
        with precision(dps_):
            v0 = acb_mat([[acb(re_, im_)] for re_, im_ in vals])
            for tg in targets:
                chain = [full(base)] + [full(p) for p in tg.get("via", [])] + [full(tg["point"])]
                v, segs = v0, []
                for a, b in zip(chain[:-1], chain[1:]):
                    seg = _segment(system, a, b, lp, tg.get("side"), prescription, float(rho_), symanzik)
                    if seg is None:
                        continue
                    de, pts, verts, rec = seg
                    # without singular points any step length converges; a fictitious point sets it
                    pts = pts or [SingularPoint(-1 + 0j, None, None, 0)]
                    v = (Transporter(de, pts).fundamental(verts) * v).mid()
                    segs.append(rec)
                out.append((v, segs))
        return out

    rho = Fraction(str(rho))
    first = one_pass(dps, rho)
    second = one_pass(dps + 15, rho / 2) if verify else None
    res = {"eps": str(eps), "dps": dps, "base": full(base), "masters": masters, "targets": []}
    with mp.workdps(dps + 30):
        conv = lambda e: mp.mpc(mp.mpf(e.real.mid().str(dps + 25, radius=False)),
                                mp.mpf(e.imag.mid().str(dps + 25, radius=False)))
        for k, tg in enumerate(targets):
            v1 = [conv(first[k][0][i, 0]) for i in range(system.n)]
            entry = {"name": tg.get("name", f"T{k + 1}"), "point": full(tg["point"]), "segments": first[k][1]}
            best = v1
            if second:
                best = [conv(second[k][0][i, 0]) for i in range(system.n)]
                scale = max(abs(x) for x in best) or mp.mpf(1)
                dig = [float(-mp.log10(abs(a - b) / max(abs(b), scale * mp.mpf(10) ** (-dps)) + mp.mpf(10) ** (-dps - 14)))
                       for a, b in zip(v1, best)]
                entry["digits_min"] = round(min(dig), 1)
            entry["values"] = {m: mp.nstr(x, dps) for m, x in zip(masters, best)}
            res["targets"].append(entry)
            log(f"  {entry['name']}: {entry['point']}  transport digits {entry.get('digits_min')}")
    return res


def eval_from_config(cfg: dict, base_dir=".", log=print) -> dict:
    """cfg: de, eps, params, base, values (a result file of `unica run`, or {master: number}),
    prescription, targets, dps, rho, verify, force; optional F or family (see docs/input_format.md)."""
    from .run import load_system_ref
    system = load_system_ref(cfg["de"], base_dir)
    values = cfg["values"]
    if isinstance(values, str):
        r = json.loads((Path(base_dir) / values).read_text())
        values = check_result(r, cfg["eps"], cfg["base"], cfg.get("params") or {}, system.vars,
                              bool(cfg.get("force", False)), log)
    params = cfg.get("params") or {}
    return evaluate_at(system, values, cfg["base"], cfg["targets"], cfg["eps"], params,
                       cfg.get("prescription"), int(cfg.get("dps", 30)), cfg.get("rho", "1/3"),
                       bool(cfg.get("verify", True)), log=log,
                       symanzik=symanzik_from_config(cfg, list(system.vars) + [k for k in params if k not in system.vars]))
