"""Command line.

  python -m unica run spec.json [-o result.json]                   solve a specification
  python -m unica build spec.json -o PREFIX [--pass 1|2|all] [--point PATTERN]
                                                                   condition blocks only
  python -m unica analyse PREFIX.pass1.json PREFIX.pass2.json      result from condition blocks
  python -m unica plan plan.json [-o spec.json] [--survey]         lines, paths and conditions
  python -m unica eval eval.json [-o values.json]                  values at target points
  python -m unica count spec.json                                  exact number of conditions of every point
  python -m unica scout spec.json                                  free constants and points worth computing
  python -m unica regular spec.json [-o report.json]               exact test: regular singular points?
  python -m unica spec.json                                        same as "run"

Exit code of run and analyse: 0 for the status verified or unverified (values are written),
2 for incomplete (free constants are left), 3 for failed.  Exit code of regular: 0 if all
tested points are regular, 2 if one is undecided, 3 if one is irregular.  Exit code 1: an
error in the input or in the computation.  Messages go to standard error, JSON to standard output or to
the file given by -o.  See docs/input_format.md and docs/result_format.md.
"""
import argparse
import json
import sys
from pathlib import Path

from .classes import CensusError
from .paths import BASE_POINT_RULE
from .run import NotEnough, build_passes, load_spec, point_labels, run_spec

EXIT = {"verified": 0, "unverified": 0, "incomplete": 2, "failed": 3}
COMMANDS = ("run", "build", "analyse", "plan", "eval", "count", "scout", "regular")


def log(text) -> None:
    print(text, file=sys.stderr, flush=True)


def _write(obj, out) -> None:
    text = json.dumps(obj, indent=1)
    if out:
        Path(out).write_text(text)
    else:
        print(text)


class _Parser(argparse.ArgumentParser):
    def error(self, message):                   # argparse would exit with 2, which means "incomplete" here
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def _parser() -> argparse.ArgumentParser:
    ap = _Parser(prog="unica", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="solve a specification")
    r.add_argument("spec")
    r.add_argument("-o", "--out", help="write the result to this file")
    r.add_argument("--no-verify", action="store_true", help="skip the second pass (status unverified)")
    r.add_argument("--jobs", type=int, help="number of processes")
    r.add_argument("--scout", action="store_true", help="choose the points first in double precision (see docs/input_format.md)")
    r.add_argument("--need", type=int, metavar="N",
                   help="with --scout: compute only if it expects at most N free constants (exit code 2 otherwise)")
    b = sub.add_parser("build", help="compute condition blocks and store them")
    b.add_argument("spec")
    b.add_argument("-o", "--out", metavar="PREFIX", help="write PREFIX.pass1.json and PREFIX.pass2.json")
    b.add_argument("--pass", dest="passes", choices=("1", "2", "all"), default="all", help="default: all")
    b.add_argument("--point", action="append", metavar="PATTERN",
                   help='only points whose label "<line>:t=<point>" matches (shell pattern; may be repeated)')
    b.add_argument("--list", action="store_true", help="print the labels of all points and stop")
    b.add_argument("--jobs", type=int, help="number of processes")
    a = sub.add_parser("analyse", help="free constants, values and status from stored condition blocks")
    a.add_argument("blocks", nargs="+", help="files written by build; the points of a pass may be spread over several")
    a.add_argument("--select", action="append", metavar="PATTERN", default=[],
                   help='only blocks whose label "<line>:t=<point>:<condition>" matches (may be repeated)')
    a.add_argument("--drop", action="append", metavar="PATTERN", default=[], help="leave out matching blocks")
    a.add_argument("--reference", help="known values of all masters (JSON or CSV): residual of every block, digits")
    a.add_argument("--column", help="column of the CSV file (default: the last)")
    a.add_argument("-o", "--out", help="write the result to this file")
    p = sub.add_parser("plan", help="propose lines, paths and conditions")
    p.add_argument("config")
    p.add_argument("-o", "--out", help="write the specification to this file")
    p.add_argument("--survey", action="store_true", help="class census at all singular points, nothing imposed")
    e = sub.add_parser("eval", help="continue the boundary vector to target points")
    e.add_argument("config")
    e.add_argument("-o", "--out", help="write the values to this file")
    c = sub.add_parser("count", help="number of conditions of every point, exactly and without solving the equation")
    c.add_argument("spec")
    c.add_argument("-o", "--out", help="write the table to this file")
    w = sub.add_parser("scout", help="free constants of the lines and the points worth computing, in double precision")
    w.add_argument("spec")
    w.add_argument("-o", "--out", help="write the record to this file")
    w.add_argument("--jobs", type=int, help="number of threads")
    g = sub.add_parser("regular", help="test whether the singular points of the lines are regular singular points")
    g.add_argument("spec")
    g.add_argument("-o", "--out", help="write the report to this file")
    g.add_argument("--conditions-only", action="store_true", help="only the points at which the specification imposes conditions")
    g.add_argument("--time-limit", type=float, metavar="SECONDS", help="per block and point (default: none)")
    g.add_argument("--cross-check", type=int, default=0, metavar="SIZE",
                   help="compare with Fuchs's criterion for a cyclic vector in blocks up to this size")
    g.add_argument("--certificates", action="store_true", help="include the gauge matrices of the regular points")
    return ap


def _load(path, jobs) -> dict:
    spec = load_spec(path)
    return spec if jobs is None else dict(spec, jobs=jobs)


def _run(a) -> int:
    spec = _load(a.spec, a.jobs)
    if a.no_verify:
        spec["verify"] = False
    if a.scout or a.need is not None:
        spec["scout"] = {} if a.need is None else {"need": a.need}
        spec["scout"] = spec["scout"] or True
    try:
        result = run_spec(spec, log=log)
    except NotEnough as e:
        log(str(e))
        result = {"status": "incomplete", "scout": e.record}
    _write(result, a.out)
    return EXIT[result["status"]]


def _build(a) -> int:
    from .blocks import save_blocks
    spec = _load(a.spec, a.jobs)
    if a.list:
        print("\n".join(point_labels(spec)))
        return 0
    if not a.out:
        raise ValueError("build: give the prefix of the output files with -o")
    numbers = None if a.passes == "all" else [int(a.passes)]
    sets = build_passes(spec, numbers, a.point, log=log)
    for k, blocks in zip(numbers or range(1, len(sets) + 1), sets):
        save_blocks(f"{a.out}.pass{k}.json", blocks)
        log(f"wrote {a.out}.pass{k}.json: {len(blocks.points)} of {len(blocks.header['points'])} points, "
            f"{sum(b.rank for b in blocks.blocks)} conditions")
    return 0


def _analyse(a) -> int:
    from .blocks import group_passes, load_blocks, load_reference
    from .results import add_reference, analyse
    passes = group_passes([load_blocks(f) for f in a.blocks])
    if a.select or a.drop:
        passes = [p.select(*a.select, drop=a.drop) for p in passes]
    result = analyse(passes, log=log)
    if a.reference:
        add_reference(result, passes[-1], load_reference(a.reference, passes[0].masters, a.column), log=log)
    _write(result, a.out)
    return EXIT[result["status"]]


def _eval(a) -> int:
    from .evaluate import eval_from_config
    cfg = json.loads(Path(a.config).read_text())
    _write(eval_from_config(cfg, Path(a.config).parent, log=log), a.out)
    return 0


def _regular(a) -> int:
    from .points import prepare_points
    from .regularity import describe, regularity
    from .run import load_lines, pass_settings
    from .specification import line_name
    spec = load_spec(a.spec)
    lines, _ = load_lines(spec)
    tasks, _ = prepare_points(spec, lines, pass_settings(spec)[0])
    report, verdicts = {"eps": str(spec["eps"]), "lines": []}, []
    for k, (L, de) in enumerate(lines):
        singular = de.singular_points()
        used = set()
        for t in tasks:
            if t.line_index == k and t.conditions:
                used.add("inf" if t.target == "inf" else min(singular, key=lambda p: abs(p.value - t.target)).label())
        points = None
        if a.conditions_only:
            points = [p for p in singular if p.label() in used] + (["inf"] if "inf" in used else [])
        records = regularity(de, points, time_limit=a.time_limit, cross_check=a.cross_check,
                             certificates=a.certificates)
        name = line_name(L, k)
        log(f"{name}: {de.n} masters")
        for rec in records:
            rec["conditions"] = any(x in used for x in rec["points"])
            verdicts.append(rec["regular"])
            log("  " + describe(rec) + ("" if rec["conditions"] else "; no condition here"))
        report["lines"].append({"name": name, "N": de.n, "points": records})
    report["regular"] = False if False in verdicts else None if None in verdicts else True
    log({True: "all tested points are regular singular points", None: "undecided points are left",
         False: "there are irregular singular points"}[report["regular"]])
    _write(report, a.out)
    return {True: 0, None: 2, False: 3}[report["regular"]]


def _count(a) -> int:
    from .points import local_structures, prepare_points
    from .run import load_lines, pass_settings
    spec = load_spec(a.spec)
    lines, _ = load_lines(spec)
    items = [(t, pass_settings(spec)[0]) for t in prepare_points(spec, lines, pass_settings(spec)[0])[0]]
    table, total = [], 0
    for (t, _), x in zip(items, local_structures(items, lines)):
        ranks = x.ranks(t.conditions) if x is not None else None
        rec = {"line": t.line, "t": t.t, "conditions": ranks, "rigorous": ranks is not None}
        if ranks is None:
            rec["why"] = "masters with row factors" if x is None else x.why
            log(f"{t.label}: undecided ({rec['why']}); the point is computed")
        else:
            total += sum(ranks)
            rec.update(classes=x.table(), analytic=x.analytic, forbidden=x.forbidden(t.conditions), seconds=round(x.seconds, 3))
            log(f"{t.label}: {sum(ranks)} conditions" + ("" if any(ranks) else ", skipped") + "; "
                + (" ".join(f"{k}: {v}" for k, v in rec["forbidden"].items()) or "all exponents and solutions allowed"))
        table.append(rec)
    left = sum(r["conditions"] is None for r in table)
    log(f"{lines[0][1].n} masters; {total} conditions, {sum(r['conditions'] is not None and not any(r['conditions']) for r in table)} "
        f"of {len(table)} points skipped" + (f", {left} undecided" if left else ""))
    _write({"eps": str(spec["eps"]), "points": table}, a.out)
    return 0


def _scout(a) -> int:
    spec = _load(a.spec, a.jobs)
    try:
        build_passes(dict(spec, scout={"need": -1}, verify=False), log=log)
    except NotEnough as e:
        _write({"eps": str(spec["eps"]), **e.record}, a.out)
        return 1 if e.record["free"] is None else 0 if e.record["free"] <= 1 else 2
    return 1


def _plan(a) -> int:
    from .conditions import requested_conditions
    from .plan import format_survey, plan_from_config
    cfg = json.loads(Path(a.config).read_text())
    show = lambda s: log(s) if s.startswith(("warning:", "note:")) else None          # not the progress of the survey
    res = plan_from_config(cfg, Path(a.config).parent, do_survey=a.survey, log=show)
    g = res["geometry"]
    log("letters: " + ", ".join(g["letters"]))
    if a.survey:
        log(format_survey(res["survey"]))
    else:
        for k, L in enumerate(g["lines"]):
            side = "+1 beyond the base point, -1 behind it" if L["side_reason"] in BASE_POINT_RULE else f"{L['side']:+d}"
            log(f"L{k + 1}: dir = {L['line']['dir']}, side = {side} ({L['side_reason']}); "
                + ", ".join(f"{q['t']} [{' & '.join(q['letters'])}]" for q in L["points"]))
    for sk in res["spec"]["skipped"]:
        log(f"skipped {sk['line']} t = {sk['t']}: {sk['why']} ({' & '.join(sk['letters'])})")
    for x in res["spec"].get("notes", []):
        log(f"note: {x}")
    log("conditions: " + "; ".join(
        f"{L['name']} " + ", ".join(f"t={q['t']}:{'+'.join(map(str, requested_conditions(q)))}" for q in L["points"])
        for L in res["spec"]["lines"]))
    _write(res["spec"], a.out)
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] not in COMMANDS and not argv[0].startswith("-"):
        argv.insert(0, "run")
    a = _parser().parse_args(argv)
    try:
        return {"run": _run, "build": _build, "analyse": _analyse, "plan": _plan, "eval": _eval,
                "regular": _regular, "count": _count, "scout": _scout}[a.cmd](a)
    except (ValueError, CensusError, OSError) as e:
        log(f"error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
