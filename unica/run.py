"""Run a specification: conditions at the requested points, null space, normalisation,
held-out checks, and the second pass (other precision and loop radius).

    result = run_spec(load_spec("spec.json"))

A run is a sequence of steps that can also be used one by one:

    load_lines(spec)                  the line DEs, exact (unica.specification)
    build_pass(spec, k)               the condition blocks of pass k (unica.points, unica.parallel)
    unica.results.analyse(passes)     free constants, values, comparison, status

The specification format is described in docs/input_format.md, the result in
docs/result_format.md.
"""
from __future__ import annotations

import time
from fnmatch import fnmatchcase
from fractions import Fraction

from .adaptive import Monitor, order_points
from .blocks import BlockSet, make_header
from .de import _frac
from .direction import base_point_messages, base_point_test
from .parallel import compute_points, number_of_jobs
from .points import PassSettings, compare_with, local_structures, prepare_points, without_condition
from .regularity import check_points
from .results import analyse
from .speed import configure, options
from .solve import free_constants
from .specification import base_point, by_master, load_lines, load_spec, load_system_ref

__all__ = ["NotEnough", "run_spec", "build_pass", "build_passes", "build_conditions", "load_spec", "load_lines",
           "load_system_ref", "pass_settings", "point_labels"]


class NotEnough(ArithmeticError):
    """More constants are left free than allowed by `scout`; nothing was computed.  record: that of unica.scout."""

    def __init__(self, record: dict, need: int):
        super().__init__(f"the scout expects {record['free']} free constants, at most {need} are allowed: nothing was computed")
        self.record = record


# ---------------------------------------------------------------------------- settings
def pass_settings(spec: dict) -> list:
    """PassSettings of the first pass and, unless "verify" is false, of the second one."""
    dps, rho = int(spec.get("dps", 50)), _frac(spec.get("rho", "1/3"))
    out = [PassSettings.from_spec(spec, dps, rho)]
    verify = spec.get("verify", {})
    if verify is not False:
        verify = verify if isinstance(verify, dict) else {}
        out.append(PassSettings.from_spec(spec, int(verify.get("dps", dps + 20)), verify.get("rho", rho / 2)))
        if out[1].dps <= dps or out[1].rho == rho:
            raise ValueError(f"verify: the second pass needs a higher precision than {dps} digits and another loop "
                             f"radius than rho = {rho}, otherwise it repeats the errors of the first one")
    return out


# -------------------------------------------------------------------------- conditions
def _build(spec, lines, settings, points=None, log=print, notes=()) -> list:
    """One BlockSet per PassSettings; all points of all passes share the processes."""
    items, sets = [], []
    configure(spec.get("speed"))
    test_regular = spec.get("check_regular", True)
    if not test_regular:
        notes = [*notes, "the singular points were not tested for regularity (check_regular is false)"]
    for s in settings:
        tasks, skipped = prepare_points(spec, lines, s)
        labels = [t.label for t in tasks]
        if points is not None:
            for q in points:
                if not any(fnmatchcase(x, q) for x in labels):
                    raise ValueError(f"no point matches {q!r}; points: {', '.join(labels)}")
            tasks = [t for t in tasks if any(fnmatchcase(t.label, q) for q in points)]
        sets.append(BlockSet(make_header(spec, lines, s, labels, notes, skipped)))
        items.append([(t, s) for t in tasks])
    for x in notes:
        log(f"note: {x}")
    for x in sets[0].header["skipped_points"] if sets else ():
        log(f"skipped {x['line']}:t={x['t']}: {x['why']}")
    flat = [(k, item) for k, group in enumerate(items) for item in group]
    # exact, before the numerical work: a condition at an irregular singular point is an error
    regular = check_points(lines, list({t.index: t for _, (t, _) in flat}.values())) if test_regular else {}
    jobs = number_of_jobs(spec, len(flat), lines[0][1].n)
    # exact as well: how many conditions each point gives; nothing is computed where there are none
    structures = local_structures([item for _, item in flat], lines) if options.exact else [None] * len(flat)
    done = [without_condition(t, lines[t.line_index][1], x, s.rho) for (_, (t, s)), x in zip(flat, structures)]
    if (options.adaptive > 0 or options.enough) and points is None and sets:
        _adaptive(spec, lines, settings, items, sets, regular, jobs, log, structures, done)
        return sets
    if spec.get("scout") and points is None and sets and _scouted(spec, lines, settings, items, sets, regular, jobs, log, structures, done):
        return sets
    computed = iter(compute_points([item for (_, item), r in zip(flat, done) if r is None], lines, jobs))
    current = None
    for (k, (t, _)), x, res in zip(flat, structures, done):
        if res is None:
            res = next(computed)
            if options.exact:
                compare_with(x, t, res.record)
        if k != current:
            log(f"pass: dps = {settings[k].dps}, rho = {settings[k].rho}" + (f", {jobs} processes" if jobs > 1 else ""))
            current = k
        _add_regularity(res.record, regular.get(res.record["index"]))
        sets[k].blocks += res.blocks
        sets[k].points.append(res.record)
        log(res.message())
    return sets


def _scouted(spec, lines, settings, items, sets, regular, jobs, log, structures, done) -> bool:
    """All passes with the points chosen by unica.scout.  False if the scout does not apply (then nothing was done)."""
    from .scout import applies, scout
    head, wish = sets[0].header, spec["scout"] if isinstance(spec["scout"], dict) else {}
    first = [(t, x) for (t, _), x, r in zip(items[0], structures, done) if r is None]
    why = applies([t for t, _ in first], sets[0].real) or (None if first else "no point gives a condition")
    if why is None:
        exact = {}
        for t, x in first:
            ranks = x.ranks(t.conditions) if x is not None else None
            exact[t.index] = None if ranks is None else sum(ranks)
        try:
            found = scout([t for t, _ in first], lines, settings[0].eps, settings[0].amax, exact, number_of_jobs(spec, 1 << 20, 1 << 20))
        except (ArithmeticError, ValueError) as e:          # ValueError: overflow found by scipy or numpy
            why = f"{type(e).__name__}: {e}"
    if why is not None:
        log(f"scout not used: {why}")
        need, free = wish.get("need"), None if first else sets[0].n       # without any condition all constants are free
        if need is not None and (int(need) == -1 or free is not None and free > int(need)):
            raise NotEnough({"free": free, "why": why}, int(need))
        for x in sets:
            x.header["notes"] = [*x.header["notes"], f"scout not used: {why}"]
        return False
    log(found.message())
    record = found.record()
    need = wish.get("need")
    if need is not None and found.free > int(need):
        raise NotEnough(record, int(need))
    chosen, at = {t.index for t in found.chosen}, iter(zip(structures, done))
    for k, (s, group) in enumerate(zip(settings, items)):
        known = {t.index: next(at) for t, _ in group}
        log(f"pass: dps = {s.dps}, rho = {s.rho}, {len(chosen)} points chosen by the scout" + (f", {jobs} processes" if jobs > 1 else ""))
        results = [r for _, r in known.values() if r is not None]
        todo = [(t, s) for t, _ in group if known[t.index][1] is None]
        tasks = {t.index: t for t, _ in group}

        def compute(part):
            for res in compute_points(part, lines, min(jobs, max(1, len(part)))):
                if options.exact:
                    compare_with(known[res.record["index"]][0], tasks[res.record["index"]], res.record)
                results.append(res)
                log(res.message())

        compute([x for x in todo if x[0].index in chosen])
        rest = [x for x in todo if x[0].index not in chosen]
        if k == 0 and rest:
            free, clear = free_constants([b for r in results for b in r.blocks], sets[0].n, s.dps, real=sets[0].real)
            record["free_computed"] = free
            if free > found.free or not clear:              # the choice was not good enough
                log(f"  {free} free constants" + ("" if clear else " (a rank is not clear)") + f", {found.free} expected: the other points are computed as well")
                record["fallback"] = True
                compute(rest)
                chosen |= {t.index for t, _ in rest}
        for r in sorted(results, key=lambda r: r.record["index"]):
            _add_regularity(r.record, regular.get(r.record["index"]))
            sets[k].blocks += r.blocks
            sets[k].points.append(r.record)
    left = len(items[0]) - len(sets[0].points)
    for x in sets:
        x.header["scout"] = record
        if left:
            x.header["notes"] = [*x.header["notes"], f"scout: {left} points were not computed; in double precision they do not fix further constants"]
    return True


def _adaptive(spec, lines, settings, items, sets, regular, jobs, log, structures, done) -> None:
    """All passes with the option `adaptive` or `enough` (unica.adaptive): the first one decides which points are computed."""
    at, pos = {}, iter(zip(structures, done))
    for k, group in enumerate(items):
        for t, _ in group:
            at[k, t.index] = next(pos)
    known = by_master(spec.get("known"), sets[0].header["masters"], "known") if options.enough else {}
    eps, wanted = Fraction(sets[0].header["eps"]), len(spec.get("known") or {}) or sets[0].n
    chosen = None
    for k, s in enumerate(settings):
        log(f"pass: dps = {s.dps}, rho = {s.rho}, points in the order of conditions per cost"
            + (f", {jobs} processes" if jobs > 1 else ""))
        nothing = [at[k, t.index][1] for t, _ in items[k] if at[k, t.index][1] is not None]
        free, order = order_points([x for x in items[k] if at[k, x[0].index][1] is None], lines, eps,
                                   {t.index: at[k, t.index][0] for t, _ in items[k]})
        if chosen is not None:
            order = [x for x in order if x[0].index in chosen]
        monitor = Monitor(sets[k].n, s.dps, sets[k].real, options.adaptive, wanted, known if options.enough else None)
        results = compute_points(free + order, lines, min(jobs, max(1, len(order))))
        found = []
        for res in nothing:
            _add_regularity(res.record, regular.get(res.record["index"]))
            found.append(res)
            log(res.message())
        tasks = {t.index: t for t, _ in items[k]}
        for i, res in enumerate(results):
            if options.exact:
                compare_with(at[k, res.record["index"]][0], tasks[res.record["index"]], res.record)
            _add_regularity(res.record, regular.get(res.record["index"]))
            found.append(res)
            log(res.message())
            if chosen is None and i >= len(free) and monitor.add(res):
                break
        results.close()                                   # stops what is still being computed
        if chosen is None:
            chosen = {r.record["index"] for r in found}
            left = len(items[k]) - len(found)
            if left:
                log("  " + monitor.note(left))
                for x in sets:
                    x.header["notes"] = [*x.header["notes"], monitor.note(left)]
        for r in sorted(found, key=lambda r: r.record["index"]):
            sets[k].blocks += r.blocks
            sets[k].points.append(r.record)


def _add_regularity(record: dict, found: dict | None) -> None:
    """Pole order of A and the verdict of the exact test (unica.regularity) for a point record."""
    if found is None:
        return
    record.update(found)
    if found["regular"] is None:
        record.setdefault("notes", []).append(
            f"pole of order {found['matrix_pole_order']} in the equation: the test for a regular singular point reached its time limit, "
            "so it is not established that the point is regular; the conditions were imposed all the same")
    elif found["regular"] is False:
        record.setdefault("notes", []).append(
            "irregular singular point: exponent classes have no meaning here, and no condition can be imposed")


def build_passes(spec: dict, passes=None, points=None, log=print) -> list:
    """Condition blocks of the passes with the given numbers (1, 2; default all).
    points: shell patterns on the point labels "<line>:t=<point>" (default all points)."""
    settings = pass_settings(spec)
    if passes is not None:
        bad = [k for k in passes if not 1 <= k <= len(settings)]
        if bad:
            raise ValueError(f"no pass {bad[0]}: the specification has {len(settings)}")
        settings = [settings[k - 1] for k in passes]
    lines, notes = load_lines(spec)
    test, warnings = _test_base_point(spec, lines, log)
    sets = _build(spec, lines, settings, points, log, notes)
    for x in sets:
        x.header["notes"] = [*warnings, *x.header["notes"]]
        x.header["base_point_test"] = test
    return sets


def _test_base_point(spec: dict, lines, log) -> tuple[dict, list]:
    """Test whether the base point is Euclidean, if F is given; (outcome, warnings).  It changes no number."""
    known = [x for x in (base_point(L, de) for L, de in lines) if x is not None]
    base = {k: v for x in known for k, v in x.items()} if known else None
    test = base_point_test(spec, base, spec.get("params"))
    warnings, notices = base_point_messages(test, bool(spec.get("real", False)))
    for x in warnings:
        log(f"warning: {x}")
    for x in notices:
        log(f"note: {x}")
    return test, warnings


def build_pass(spec: dict, number: int = 1, points=None, log=print) -> BlockSet:
    """Condition blocks of one pass (1 or 2)."""
    return build_passes(spec, [number], points, log)[0]


def build_conditions(spec: dict, lines, dps: int, rho: Fraction, log=print) -> tuple[list, list]:
    """(condition blocks, point records) at an explicit precision and loop radius, for line
    DEs that are already loaded: lines = [(line entry, LineDE)]."""
    spec = dict(spec, lines=[L for L, _ in lines])
    built = _build(spec, lines, [PassSettings.from_spec(spec, dps, rho)], log=log)[0]
    return built.blocks, built.points


def point_labels(spec: dict) -> list:
    """Labels "<line>:t=<point>" of all points of the specification."""
    return [t.label for t in prepare_points(spec, load_lines(spec)[0], pass_settings(spec)[0])[0]]


# --------------------------------------------------------------------------------- run
def run_spec(spec: dict, log=print) -> dict:
    """All passes and the analysis.  Check result["status"] before using the values."""
    start = time.time()
    sets = build_passes(spec, log=log)
    result = analyse(sets, log=log)
    if "scout" in sets[0].header:
        result["scout"] = sets[0].header["scout"]
    result["seconds"] = round(time.time() - start, 1)
    return result
