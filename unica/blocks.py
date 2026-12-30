"""Condition blocks as data: build once, store, merge, select, compare.

A BlockSet holds the conditions of one pass (one precision and loop radius).  Its file is
JSON: a header with everything the analysis needs (schema, eps, masters, known values,
hashes of the inputs), one record per computed point, and the condition matrices.  Matrix
entries are written exactly, as hexadecimal floating-point numbers "0x<mantissa>p<exponent>"
= mantissa * 2^exponent with the bits of the working precision (docs/result_format.md).

    a, b = load_blocks("job1.pass1.json"), load_blocks("job2.pass1.json")
    p1 = merge_blocks([a, b])                       # the points of one pass, any subset per file
    fin = p1.select("*:exponent")                 # patterns on "<line>:t=<point>:<condition>"
    count_constants(fin)                            # free constants after / without each block
    residuals(fin, reference)                       # is a known vector compatible with each block?
    unica.results.analyse([p1, p2])                 # the same result as `unica run`
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
from dataclasses import dataclass, field, replace
from fnmatch import fnmatchcase
from pathlib import Path

import mpmath as mp
from flint import acb, acb_mat, arb

from .conditions import ALIASES, ConditionBlock, current_label
from .solve import count, null_space
from .specification import base_point, line_name

__all__ = ["BlockSet", "SCHEMA", "save_blocks", "load_blocks", "merge_blocks", "group_passes", "count_constants",
           "solve_blocks", "residuals", "load_reference"]

SCHEMA = "unica-blocks/1"


# ------------------------------------------------------------------------- the container
@dataclass
class BlockSet:
    """Conditions of one pass.  header: see `make_header`; points: per-point records."""
    header: dict
    blocks: list = field(default_factory=list)
    points: list = field(default_factory=list)

    @property
    def dps(self) -> int:
        return int(self.header["dps"])

    @property
    def n(self) -> int:
        return int(self.header["N"])

    @property
    def real(self) -> bool:
        return bool(self.header.get("real", False))

    @property
    def masters(self) -> list:
        return self.header["masters"]

    def missing_points(self) -> list:
        """Labels of the points of the specification that have not been computed."""
        done = {p["index"] for p in self.points}
        return [label for k, label in enumerate(self.header["points"]) if k not in done]

    def select(self, *patterns, drop=(), where=None) -> "BlockSet":
        """The blocks whose label "<line>:t=<point>:<condition>" matches one of the shell
        patterns (all blocks if none is given) and none of `drop`; where: optional
        predicate on the ConditionBlock.  A pattern that matches nothing is an error."""
        patterns = [current_label(q) for q in patterns]
        drop = [current_label(q) for q in ([drop] if isinstance(drop, str) else drop)]
        for q in [*patterns, *drop]:
            if not any(fnmatchcase(b.label, q) for b in self.blocks):
                raise ValueError(f"no condition block matches {q!r}; labels: {', '.join(b.label for b in self.blocks)}")
        keep = [b for b in self.blocks
                if (not patterns or any(fnmatchcase(b.label, q) for q in patterns))
                and not any(fnmatchcase(b.label, q) for q in drop) and (where is None or where(b))]
        header = dict(self.header, selection=[b.label for b in keep])
        return replace(self, header=header, blocks=keep)


def _canonical_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def line_hash(de) -> str:
    """Hash of the exact line DE after substitution of eps and the parameters."""
    h = hashlib.sha256(json.dumps([de.n, [str(c) for c in de.q.coeffs()]]).encode())
    for Pk in de.P:
        for row in Pk:
            h.update((" ".join(map(str, row)) + "\n").encode())
    return h.hexdigest()


def _portable_spec(spec: dict) -> dict:
    """The specification without private keys; inline DEs are replaced by their hash."""
    out = copy.deepcopy({k: v for k, v in spec.items() if not k.startswith("_")})
    for L in out.get("lines", []):
        de = L.get("de")
        if isinstance(de, dict) and ("A" in de or "matrices" in de):
            L["de"] = {"inline_sha256": _canonical_hash(de)}
    return out


# keys of a specification that do not change the conditions
_NOT_IN_HASH = {"dps", "rho", "verify", "jobs", "count", "known", "checks", "min_digits", "real", "loops",
                "check_integrability", "check_regular", "F", "family", "speed", "rules", "skipped", "notes", "reason", "comment"}


def make_header(spec: dict, lines, settings, labels, notes=(), skipped=()) -> dict:
    """Header of a BlockSet.  lines: [(line entry, LineDE)]; labels: all points of the
    specification; notes, skipped: from load_lines and prepare_points."""
    from . import __version__
    clean = _portable_spec(spec)
    physics = {k: v for k, v in clean.items() if k not in _NOT_IN_HASH}
    physics["lines"] = [{k: v for k, v in L.items() if k != "de"} for L in physics["lines"]]   # hashed exactly below
    n = lines[0][1].n
    named = [(line_name(L, k), L, de) for k, (L, de) in enumerate(lines)]
    base = next((x for x in (base_point(L, de) for _, L, de in named) if x is not None), None)
    return {"schema": SCHEMA, "unica_version": __version__, "eps": str(settings.eps), "dps": settings.dps,
            "rho": str(settings.rho),
            "classes": {k: getattr(settings, k) for k in ("amax", "dmax", "adenom", "pmax")},
            "N": n, "masters": list(lines[0][1].masters) or [str(i) for i in range(n)],
            "base": base, "params": {k: str(v) for k, v in spec.get("params", {}).items()},
            "real": bool(spec.get("real", False)), "points": list(labels),
            "sha256": {"conditions": _canonical_hash(physics),
                       "systems": {name: de.meta.get("system_sha256") for name, _, de in named},
                       "lines": {name: line_hash(de) for name, _, de in named}},
            "notes": list(notes), "skipped_points": list(skipped), "spec": clean}


# --------------------------------------------------------------------------------- files
def _number(x: arb) -> str:
    m, e = x.mid().man_exp()
    m = int(m)
    return f"{'-' if m < 0 else ''}{hex(abs(m))}p{int(e)}"


def _parse_number(s: str) -> arb:
    m, e = s.split("p")
    return arb((int(m, 16), int(e)))


def block_to_json(b: ConditionBlock) -> dict:
    return {"label": b.label, "condition": b.kind, "count": b.rank, "meta": b.meta,
            "matrix": [[[_number(x.real), _number(x.imag)] for x in row] for row in b.matrix.tolist()],
            "columns": b.matrix.ncols()}


def block_from_json(d: dict) -> ConditionBlock:
    rows = [[acb(_parse_number(re), _parse_number(im)) for re, im in row] for row in d["matrix"]]
    if len(rows) != d["count"] or any(len(r) != d["columns"] for r in rows):
        raise ValueError(f"block {d['label']}: the matrix does not have the stated size")
    return ConditionBlock(current_label(d["label"]), ALIASES.get(d["condition"], d["condition"]), d["count"], acb_mat(rows) if rows else acb_mat(0, d["columns"]),
                          d.get("meta", {}))


def save_blocks(path, blocks: BlockSet) -> None:
    """Write a BlockSet.  The file is replaced only when it is complete."""
    path = Path(path)
    data = {**blocks.header, "point_records": blocks.points, "blocks": [block_to_json(b) for b in blocks.blocks]}
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(data, separators=(",", ":")))
    os.replace(tmp, path)


def load_blocks(path) -> BlockSet:
    data = json.loads(Path(path).read_text())
    schema = data.get("schema") if isinstance(data, dict) else None
    if schema != SCHEMA:
        raise ValueError(f"{path}: not a file of condition blocks of version {SCHEMA} (schema: {schema!r})")
    blocks = [block_from_json(b) for b in data.pop("blocks")]
    points = data.pop("point_records")
    if any(b.matrix.ncols() != data["N"] for b in blocks):
        raise ValueError(f"{path}: a block does not have N = {data['N']} columns")
    return BlockSet(data, blocks, points)


# ---------------------------------------------------------------------- merge and compare
def check_compatible(sets) -> None:
    """The sets must come from the same conditions on the same differential equations."""
    first = sets[0].header
    for s in sets[1:]:
        for key in ("eps", "N", "masters", "base", "params", "classes", "sha256", "points"):
            if s.header[key] != first[key]:
                raise ValueError(f"condition blocks do not belong together: different {key}")
        for key in ("known", "checks", "real", "min_digits", "count"):
            if s.header["spec"].get(key) != sets[0].header["spec"].get(key):
                raise ValueError(f"condition blocks do not belong together: different {key!r} in the specification")


def merge_blocks(sets) -> BlockSet:
    """Join the points of one pass that were computed separately.  The order of points and
    blocks is that of the specification, so the result does not depend on the splitting."""
    sets = list(sets)
    check_compatible(sets)
    first = sets[0]
    for s in sets[1:]:
        if (s.header["dps"], s.header["rho"]) != (first.header["dps"], first.header["rho"]):
            raise ValueError("cannot merge blocks of different passes (dps, rho)")
    points = sorted((p for s in sets for p in s.points), key=lambda p: p["index"])
    double = {a["index"] for a, b in zip(points, points[1:]) if a["index"] == b["index"]}
    if double:
        raise ValueError(f"points computed more than once: {', '.join(first.header['points'][k] for k in sorted(double))}")
    blocks = sorted((b for s in sets for b in s.blocks), key=lambda b: b.meta["point"])      # stable
    header = dict(first.header)
    selections = [s.header.get("selection") for s in sets]
    if any(x is not None for x in selections):
        header["selection"] = [b.label for b in blocks]
    return BlockSet(header, blocks, points)


def group_passes(sets) -> list:
    """The passes contained in the given sets, each merged from its parts, the least precise
    one first."""
    groups: dict = {}
    for s in sets:
        groups.setdefault((s.dps, s.header["rho"]), []).append(s)
    return [merge_blocks(groups[key]) for key in sorted(groups)]


def solve_blocks(blocks: BlockSet, real: bool | None = None):
    """NullSpace of all blocks of the set."""
    return null_space(blocks.blocks, blocks.n, blocks.dps, real=blocks.real if real is None else real)


def count_constants(blocks: BlockSet, real: bool | None = None, leave_one_out: bool = True) -> dict:
    """Free constants after adding the blocks one by one, and without each block."""
    return count(blocks.blocks, blocks.n, blocks.dps, real=blocks.real if real is None else real,
                 leave_one_out=leave_one_out)


def residuals(blocks: BlockSet, reference) -> list:
    """Test each block on a known vector of masters (list of numbers).  Per block:
    `digits` = -log10 of the largest |row . v| / (|row| |v|); a condition that the vector
    satisfies gives about the working precision, a wrong one a few digits."""
    dps = blocks.dps
    if len(reference) != blocks.n:
        raise ValueError(f"the reference has {len(reference)} values for {blocks.n} masters")
    out = []
    with mp.workdps(dps + 20):
        v = [mp.mpmathify(x) for x in reference]
        size = mp.sqrt(sum(abs(x) ** 2 for x in v))
        conv = lambda x: mp.mpc(*(mp.mpf(p.mid().str(dps + 15, radius=False)) for p in (x.real, x.imag)))
        for b in blocks.blocks:
            worst = mp.mpf(0)
            for row in b.matrix.tolist():
                r = [conv(x) for x in row]
                norm = mp.sqrt(sum(abs(x) ** 2 for x in r)) * size
                if norm > 0:
                    worst = max(worst, abs(mp.fsum(x * y for x, y in zip(r, v))) / norm)
            out.append({"label": b.label, "condition": b.kind, "count": b.rank,
                        "digits": round(float(-mp.log10(worst)) if worst > 0 else float(dps), 1)})
    return out


def load_reference(path, masters, column: str | None = None) -> list:
    """Reference values in the order of the masters.  CSV: one line per master, `column`
    (default: the last one).  JSON: a result file, {master: value} or a list."""
    from .evaluate import parse_complex
    path = Path(path)
    if path.suffix == ".csv":
        with open(path, newline="") as fh:
            table = list(csv.DictReader(fh))
        column = column or list(table[0])[-1]
        if column not in table[0]:
            raise ValueError(f"{path}: no column {column!r}; columns: {', '.join(table[0])}")
        values = [r[column] for r in table]
    else:
        data = json.loads(path.read_text())
        if isinstance(data, dict) and "values" in data:
            data = data["values"]
        if isinstance(data, dict):
            absent = [m for m in masters if m not in data]
            if absent:
                raise ValueError(f"{path}: no value for {', '.join(absent[:5])}")
            data = [data[m] for m in masters]
        values = data
    if len(values) != len(masters):
        raise ValueError(f"{path}: {len(values)} values for {len(masters)} masters")
    longest = max(sum(ch.isdigit() for ch in str(v)) for v in values)
    with mp.workdps(max(50, longest + 10)):
        return [mp.mpc(*(mp.mpf(p) for p in parse_complex(v))) for v in values]
