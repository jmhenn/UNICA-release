"""From condition blocks to the result: null space, normalisation, comparison of the passes,
held-out checks, and an explicit status.  The result is described in docs/result_format.md.

status      meaning                                                                  values
verified    two passes agree in the number of constants, all ranks, class tables,    yes
            pole orders and digits; inputs and checks are consistent
unverified  the same for a single pass: no error estimate                            yes
incomplete  free constants are left                                                  no
failed      passes, inputs, checks or conditions contradict each other               no

The second pass changes the precision and the loop radius only.  It detects lost digits and
wrong decisions about ranks; it cannot detect a wrong side, a wrong input or a condition that
does not hold.  Only redundancy can: a block of conditions that is implied by the others, more
known values than constants, or a held-out check.  The result records what there was.
"""
from __future__ import annotations

import re

import mpmath as mp
import sympy as sp

from .blocks import BlockSet, check_compatible, count_constants, residuals, solve_blocks
from .de import _frac
from .solve import normalise
from .specification import by_master

__all__ = ["analyse", "add_reference", "SCHEMA", "STATUS"]

SCHEMA = "unica-result/1"
STATUS = ("verified", "unverified", "incomplete", "failed")


def required_digits(spec: dict, dps: int) -> float:
    """Digits required of the two-pass agreement, the inputs and the checks: "min_digits" of
    the specification, by default a quarter of the working precision of the first pass."""
    return float(spec.get("min_digits", dps / 4))


# ------------------------------------------------------------------------- known values
_DECIMAL = re.compile(r"\s*[-+]?(\d*)\.?(\d*)(?:[eE][-+]?\d+)?\s*$")


def given_digits(value) -> float:
    """Significant digits of a value written as a decimal number with a decimal point; other
    expressions are exact."""
    parts = value if isinstance(value, (list, tuple)) else [value]
    counts = []
    for x in parts:
        m = _DECIMAL.match(str(x))
        digits = (m[1] + m[2]).lstrip("0") if m and "." in str(x) else ""
        if digits:
            counts.append(len(digits))
    return max(counts, default=float("inf"))


def read_values(d: dict | None, masters, eps, params: dict, dps: int, what: str = "values", real: bool = False) -> dict:
    """{master index: mpc} from {index or name: expression in eps and the parameters, or
    [re, im]}.  Call it inside mp.workdps."""
    subs = {sp.Symbol("eps"): sp.Rational(str(_frac(eps)))}
    subs.update({sp.Symbol(k): sp.Rational(str(_frac(v))) for k, v in params.items()})
    out = {}
    for i, v in by_master(d, masters, what).items():
        if isinstance(v, (list, tuple)):
            val = mp.mpc(mp.mpf(str(v[0])), mp.mpf(str(v[1])))
        else:
            z = sp.N(sp.sympify(str(v)).subs(subs), dps + 10)
            if not z.is_number:
                raise ValueError(f"{what}: master {masters[i]!r}: no number for {', '.join(map(str, z.free_symbols))}")
            re_, im = z.as_real_imag()
            val = mp.mpc(mp.mpf(str(re_)), mp.mpf(str(im)))
        if not mp.isfinite(val):
            raise ValueError(f"{what}: the value of master {masters[i]!r} is not finite")
        if real and abs(val.imag) > abs(val) * mp.mpf(10) ** (-mp.mpf(dps) / 2):
            raise ValueError(f"{what}: master {masters[i]!r} is complex, but the specification says that the masters "
                             "are real at the base point (key 'real')")
        out[i] = val
    return out


# --------------------------------------------------------------------------- comparison
def _agreement(x, y, scale, dps: int) -> tuple[float, bool]:
    """(digits of agreement of x with y, both count as zero).  Two values below 10^(-dps/2)
    of `scale`, the largest master, count as zero and are compared in units of `scale`."""
    top = max(abs(x), abs(y))
    zero = top <= scale * mp.mpf(10) ** (-mp.mpf(dps) / 2)
    err = (top / scale if scale > 0 else mp.mpf(0)) if zero else abs(x - y) / top
    return (float(-mp.log10(err)) if err > mp.mpf(10) ** (-dps) else float(dps)), zero


def _point_differences(a: BlockSet, b: BlockSet) -> dict:
    """{what differs: labels of the points} between the records of two passes."""
    pa, pb = ({p["index"]: p for p in s.points} for s in (a, b))
    out: dict = {"numbers of conditions": [], "class tables": [], "pole orders": []}
    for k in sorted(set(pa) | set(pb)):
        x, y, label = pa.get(k), pb.get(k), a.header["points"][k]
        if x is None or y is None:
            raise ValueError(f"the passes hold different points: {label}")
        orders = [{name: q["order"] for name, q in p["poles"].items()} for p in (x, y)]
        for what, differ in (("numbers of conditions", x["conditions"] != y["conditions"]),
                             ("class tables", x["classes"] != y["classes"]), ("pole orders", orders[0] != orders[1])):
            if differ:
                out[what].append(label)
    return out


# ----------------------------------------------------------------------------- analysis
def analyse(passes, count: bool = True, log=lambda s: None) -> dict:
    """The result dictionary for one pass or several passes (BlockSets of the same
    specification).  Values are taken from the most precise pass; every other pass is
    compared with it."""
    passes = sorted(passes, key=lambda p: p.dps)
    if not passes:
        raise ValueError("no condition blocks")
    check_compatible(passes)
    if len({p.dps for p in passes}) != len(passes) or len({p.header["rho"] for p in passes}) != len(passes):
        raise ValueError("the passes must differ in precision and in loop radius")
    if any([b.label for b in p.blocks] != [b.label for b in passes[0].blocks] for p in passes[1:]):
        raise ValueError("the passes hold different condition blocks")
    head = passes[0].header
    spec, masters = head["spec"], head["masters"]
    need = required_digits(spec, passes[0].dps)
    failed, solved = [], []
    digits = min([need] + [given_digits(v) - 1 for v in (spec.get("known") or {}).values()])
    for p in passes:
        input_tol = 10.0 ** (-min(digits, p.dps / 2))         # accepted misfit of more inputs than constants
        with mp.workdps(p.dps + 10):
            known, checks = (read_values(spec.get(k), masters, head["eps"], spec.get("params", {}), p.dps, k, p.real)
                             for k in ("known", "checks"))
        if set(known) & set(checks):
            raise ValueError(f"checks must be held out, but these masters are also known values: "
                             f"{', '.join(masters[i] for i in sorted(set(known) & set(checks)))}")
        ns = solve_blocks(p)
        log(f"null space (dps = {p.dps}, rho = {p.header['rho']}): {ns.summary()}")
        solved.append((p, ns, normalise(ns, known, checks, p.dps, input_tol), known))

    first, ns1, _, _ = solved[0]
    best, ns, sol, known = solved[-1]                   # the most precise pass gives the values
    result = {"schema": SCHEMA, "unica_version": head["unica_version"], "status": None, "status_reasons": [],
              "warnings": _warnings(passes, spec), "eps": head["eps"], "base": head["base"], "params": head["params"],
              "dps": first.dps, "rho": head["rho"], "classes": head["classes"], "min_digits": need,
              "N": head["N"], "masters": masters, "sha256": head["sha256"], "points": first.points,
              "skipped_points": head["skipped_points"], "null_space": ns1.summary(),
              "inputs": [masters[i] for i in sorted(known)],
              "input_residual": sol.get("input_residual"), "input_conditioning": sol.get("input_conditioning")}
    if "base_point_test" in head:
        result["base_point_test"] = head["base_point_test"]
    _record_normalisation(result, spec)
    if "selection" in head:
        result["selection"] = head["selection"]
    if count and spec.get("count", True) and first.blocks:
        c = result["count"] = count_constants(first)
        log("  count: " + "; ".join(f"{x['block']} -> {x['free_after']}" for x in c["sequence"]))
    for other in solved[:-1]:
        _compare(result, other, solved[-1], failed, need)

    for p, space, _, _ in solved:
        failed += [f"dps = {p.dps}: the number of free constants cannot be trusted: {x}" for x in space.flags]
    incomplete = None
    if sol["values"] is not None:
        _judge_values(result, sol, known, spec, best.dps, need, failed)
    elif ns.dim == 0:
        failed.append("the conditions have no common solution besides zero (null dimension 0)")
    elif sol["contradiction"]:
        failed.append("the known values contradict the conditions or each other: " + sol["note"])
    elif ns.dim > len(known):
        incomplete = f"{ns.dim} free constants, {len(known)} known values"
    else:
        incomplete = "the known values do not fix all free constants: " + sol.get("note", "")
    _finish(result, sol["values"], incomplete, failed, best.dps, len(passes), len(known) - ns.dim)
    log(f"status: {result['status']}" + "".join(f"\n  {r}" for r in result["status_reasons"])
        + "".join(f"\n  warning: {r}" for r in result["warnings"]))
    return result


def _warnings(passes, spec) -> list:
    head = passes[0].header
    planned = spec.get("notes", [])                     # remarks of the planner, e.g. sides that are a choice
    out = list(head["notes"]) + [str(x) for x in (planned if isinstance(planned, list) else [planned])]
    out += [f"{q['line']}:t={q['t']}: {x}" for q in passes[0].points for x in q.get("notes", [])]
    if "selection" in head:
        out.append("only a selection of the conditions was used")
    for p in passes:
        if p.missing_points():
            out.append(f"dps = {p.dps}: points not computed: {', '.join(p.missing_points())}")
    return out


def _record_normalisation(result, spec) -> None:
    found = {L.get("name", f"L{k + 1}"): L["normalisation"] for k, L in enumerate(spec["lines"]) if L.get("normalisation")}
    if spec.get("normalisation"):
        found = {"all lines": spec["normalisation"], **found}
    if found:
        result["normalisation"] = found


def _compare(result, other, reference, failed, need) -> None:
    """Compare a pass with the most precise one; contradictions are appended to failed."""
    (p, ns_p, sol_p, _), (best, ns, sol, _) = other, reference
    differences = _point_differences(p, best)
    where = f"passes with dps = {p.dps} and {best.dps}"
    for what, labels in differences.items():
        if labels:
            failed.append(f"{where}: different {what} at {', '.join(labels)}")
    if ns_p.dim != ns.dim:
        failed.append(f"{where}: null dimensions {ns_p.dim} and {ns.dim}")
    rec = {"dps": best.dps, "rho": best.header["rho"], "null_space": ns.summary(),
           "ranks_agree": not differences["numbers of conditions"], "classes_agree": not differences["class tables"],
           "poles_agree": not differences["pole orders"], "null_dim_agree": ns_p.dim == ns.dim, "digits_min": None}
    if sol_p["values"] is not None and sol["values"] is not None:
        with mp.workdps(best.dps + 10):
            scale = max(abs(x) for x in sol["values"])
            pairs = [_agreement(a, b, scale, p.dps) for a, b in zip(sol_p["values"], sol["values"])]
        digits = [round(x, 1) for x, _ in pairs]
        rec["digits_min"] = min(digits)
        old = result.get("digits_per_master", digits)
        result["digits_per_master"] = [min(x, y) for x, y in zip(old, digits)]
        result["zero_masters"] = [m for m, (_, zero) in zip(result["masters"], pairs) if zero]
        if min(digits) < need:
            failed.append(f"{where}: the values agree to {min(digits):.1f} digits only (required: {need:g})")
    rec["points"] = best.points
    if "verify" not in result:                          # with more than two passes: the first against the best
        result["verify"] = rec


def _judge_values(result, sol, known, spec, dps, need, failed) -> None:
    """Are the known values reproduced (they may be more than the constants), and the checks?"""
    values, masters = sol["values"], result["masters"]
    given = {k: {i: given_digits(v) for i, v in by_master(spec.get(k), masters, k).items()} for k in ("known", "checks")}
    with mp.workdps(dps + 10):
        scale = max(abs(x) for x in values)
        for i, v in sorted(known.items()):
            d, _ = _agreement(values[i], mp.mpc(v), scale, dps)
            if d < min(need, given["known"][i] - 1):
                failed.append(f"the known values contradict the conditions or each other: "
                              f"master {masters[i]} is reproduced to {d:.1f} digits")
        if sol.get("checks"):
            result["checks"] = {}
            for i, c in sorted(sol["checks"].items()):
                d, _ = _agreement(c["predicted"], c["reference"], scale, dps)
                result["checks"][masters[i]] = round(d, 1)
                want = min(need, given["checks"][i] - 1)            # a reference with few digits
                if d < want:
                    failed.append(f"check of master {masters[i]}: {d:.1f} digits (required: {want:g})")


def _finish(result, values, incomplete, failed, dps, n_passes, extra_inputs) -> None:
    """Redundancy, status and values."""
    red = {"redundant_blocks": [x["block"] for x, s in zip(result.get("count", {}).get("leave_one_out", []),
                                                           result.get("count", {}).get("sequence", []))
                                if x["redundant"] and s["conditions"] > 0],
           "extra_inputs": max(0, extra_inputs), "checks": len(result.get("checks", {}))}
    result["redundancy"] = red
    if failed:
        result["status"], result["status_reasons"] = "failed", failed + ([incomplete] if incomplete else [])
    elif incomplete:
        result["status"], result["status_reasons"] = "incomplete", [incomplete]
    else:
        result["status"] = "verified" if n_passes > 1 else "unverified"
        if n_passes == 1:
            result["status_reasons"].append("single pass: precision and loop radius were not varied")
        if not any(red.values()):
            result["status_reasons"].append("no redundancy (no implied block of conditions, no extra input, no held-out "
                                            "check): a wrong side, input or condition would not be noticed")
    if values is not None:
        result["rejected_values" if failed else "values"] = {
            result["masters"][i]: mp.nstr(v, dps) for i, v in enumerate(values)}


def add_reference(result: dict, blocks: BlockSet, reference, log=lambda s: None) -> None:
    """Compare with known values of all masters (list): the residual of every block on the
    reference vector and, if there are values, their digits of agreement.  For information
    only; the status does not change."""
    rec = {"residuals": residuals(blocks, reference)}
    for x in rec["residuals"]:
        log(f"  reference: {x['label']}: {x['count']} conditions, residual 10^-{x['digits']:g}")
    values = result.get("values") or result.get("rejected_values")
    if values:
        with mp.workdps(blocks.dps + 10):
            found = [mp.mpmathify(values[m]) for m in result["masters"]]
            scale = max(map(abs, reference))
            digits = [round(_agreement(x, mp.mpc(y), scale, blocks.dps)[0], 1) for x, y in zip(found, reference)]
        rec["digits_per_master"], rec["digits_min"] = digits, min(digits)
        log(f"  reference: the values agree to at least {min(digits):g} digits")
    result["reference"] = rec
