"""Switches of the speed-ups.  They change the cost, not the conditions.

Every speed-up can be switched off, which gives an independent check:

  apparent   points where every solution is analytic (exact test) give no condition and are not
             computed; paths need not go around them
  load       reading the equation: free symbols and hash of a system are determined once
  workers    parallel runs keep one process per job for all points (the equation is read once)
             instead of a fresh process for every point
  share      parallel runs share the steps of the paths through files in a temporary folder
  compiled   the Taylor recurrence in C (unica/_ckern.c); without a compiler the Python code is used
  projectors projectors on the exponent classes as polynomials of the loop matrix
  lazy       loop and census first; no transport to a point that gives no condition
  adjoint    1: transport of the condition rows with the adjoint equation instead of the N x N matrix, where the
             estimated work is less; 2: always
  count      ranks by elimination in blocks, and the table of the count of free constants from one elimination
             instead of two eigenvalue problems per point
  tuned      step size and the extra bits of products from the digit goal (the order of the series always follows from
             it); a point where the digits do not decide a rank is repeated with more digits
  noise      the errors of the projectors and nilpotent parts, which decide logarithms and ranks, are estimated entry by
             entry from the error estimate of the loop matrix (first-order perturbation theory) instead of one
             number 10^(-dps) |P|^2 |M|
  rescale    the equation of a line is transported for J_i = 2^(-d_i) I_i, the powers of two chosen from the sizes of
             the entries of A (unica.de.rescaling); the conditions are returned for I
  adaptive   0: all points.  k > 0: the points are taken in the order of conditions per cost, and
             the run stops after k further points that add nothing (then this is noted in the result), but
             not before the free constants are at most the known values of the specification.  Give known
             values: without them the run can stop too early (unica.adaptive)
  exact      the number of conditions of every point is determined before the numerical work, from the equation
             alone (unica.exact); points with the number zero are not computed, the others are compared with it
  local      the conditions of a point from the local series of the adjoint equation (unica.local) instead of a loop, projectors
             and numerical ranks; the loop is computed where this does not apply
  geometry   planning of the paths: the length of a step in closed form instead of by bisection, polygons and their
             costs kept
  fork       parallel runs: one helper process prepares each line once and forks a child per point, the most expensive
             points first (unica.forks; not on macOS)
  split      a large equation is read and restricted to the line by `jobs` processes (unica.forks; not on macOS)
  spare      with fork: when fewer points than processes are left, the compiled kernels of these points use several threads
  enough     points in the order of conditions per cost, until no further condition is possible: the known values
             of the specification fix all masters, or one free constant is left.  The values cannot change, but the
             result holds fewer conditions that test each other.  Off by default
  threads    threads of the compiled kernel (columns are independent)
  labels     not a speed-up but a safeguard, and not switched off by "off": the exponent classes (a, f) of the exact analysis
             are taken from the equation at a second eps (-1/1000003) and only confirmed at the eps of the run, so that two
             labels that are the same number at this eps (eps = -1/10: 0 = 1/2 + 5 eps) cannot be confused (unica.exact).
             The census of a loop matrix is held to the same classes (unica.points); a point that fails stops the run.
             Needs eps as a symbol in the equation; without it, and with labels=0, a point with an exponent that has two
             labels is left to the loop matrix, which refuses such an eps, and an exponent outside the window that is
             equal to a label at this eps is not noticed

The settings come from the environment variable UNICA_SPEED or the specification key "speed", a string
such as "adjoint=0,adaptive=3"; "off" or "all=0" switches everything off, and later entries win."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, fields

__all__ = ["Options", "options", "configure", "active"]


@dataclass
class Options:
    apparent: int = 1
    load: int = 1
    workers: int = 1
    share: int = 1
    compiled: int = 1
    projectors: int = 1
    lazy: int = 1
    adjoint: int = 1
    count: int = 1
    tuned: int = 1
    noise: int = 1
    rescale: int = 1
    adaptive: int = 0
    exact: int = 1
    local: int = 1
    geometry: int = 1
    fork: int = 1
    split: int = 1
    spare: int = 1
    enough: int = 0
    threads: int = 1
    labels: int = 1


_SWITCHES = [f.name for f in fields(Options) if f.name not in ("adaptive", "enough", "threads", "labels")]
options = Options()


def _apply(o: Options, text) -> None:
    items = text.items() if isinstance(text, dict) else [x.partition("=")[::2] for x in str(text).replace(" ", "").split(",") if x]
    for name, value in items:
        if name == "off" or name == "all":
            value = 0 if name == "off" else int(value)
            for s in _SWITCHES:
                setattr(o, s, value)
        elif name in Options.__dataclass_fields__:
            setattr(o, name, int(value) if value != "" else 1)
        else:
            raise ValueError(f"unknown speed option {name!r}; known: {', '.join(Options.__dataclass_fields__)}")


def configure(text=None) -> Options:
    """Set the options from the defaults, then `text` (the specification), then UNICA_SPEED."""
    new = Options()
    for x in (text, os.environ.get("UNICA_SPEED")):
        if x:
            _apply(new, x)
    for f in fields(Options):
        setattr(options, f.name, getattr(new, f.name))
    return options


def active() -> dict:
    return asdict(options)


configure()
