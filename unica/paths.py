"""Paths from the base point t = 0 to a singular point, and small loops around it.

A target is a finite singular point t_k or "inf".  The path is a polygon in the complex
t plane; the loop starts and ends at the last vertex of the path (the approach point p).

Default path to a real t_k: along the real axis; every singular point s strictly between 0
and t_k is passed on a small detour  s - r -> s + i*side*r -> s + r  (side = +1: above,
i.e. Im t > 0, side = -1: below).  The `sides` argument may give a different side for each
intermediate point.  Default path to a non-real t_k: the straight segment, which passes no
real singular point (it stays in the half plane of t_k); `side` is not used.  Any other path
is given explicitly as a list of vertices.

Side if none is given (default_side): above the real axis for a point beyond the base point
(t > 0, and for infinity), below it for a point behind the base point (t < 0).  This is the side
of m^2 - i0 if the base point is Euclidean: there F = F0 + t F1 with F0 > 0, so F = 0 needs
F1 < 0 for t > 0 and F1 > 0 for t < 0, and Im F < 0 means Im t > 0 in the first case and
Im t < 0 in the second.  For a base point that is not Euclidean the rule is only a default.

The loop is a regular polygon of radius r = rho * d_k around t_k (d_k = distance from t_k to
the nearest other singular point or to the base point), traversed counterclockwise.  For
"inf" the loop is a large circle |t| = R around all finite singular points, traversed
clockwise (counterclockwise in the local variable 1/t).

Why the default route stays on the intended sheet for every 0 < rho < 1: a detour lies in the
disc |t - s| <= rho d_s, where d_s is the distance from s to the nearest other singular point
(real or complex), to the base point or to the end point.  The open disc of radius d_s contains
no other singular point, so shrinking the detour to an infinitesimal one crosses nothing.  The
approach point t_k - r lies between the last detoured point and t_k.  The result is checked
again on the finished polygon by winding numbers.

"Real singular point" means imaginary part exactly zero.  unica.de guarantees this for the
roots it computes (flint certifies which roots are real).  Two singular points that agree to
a relative 1e-10 cannot be separated by paths with double-precision vertices; if they matter
for the route, an error is raised.
"""
from __future__ import annotations

import cmath
import math
from dataclasses import dataclass, field

__all__ = ["Route", "route_to", "path_to_regular", "RESOLUTION", "default_side", "DEFAULT_SIDE_REASON", "BASE_POINT_RULE"]

LOOP_VERTICES = 8
INF_VERTICES = 16
RESOLUTION = 1e-10          # smallest relative distance of singular points that a route may rely on


def _pair(z: complex) -> list:
    return [float(z.real), float(z.imag)]


@dataclass
class Route:
    target: complex | str           # position of t_k, or "inf"
    path: list                      # vertices 0 -> p
    loop: list                      # closed polygon starting and ending at p
    radius: float                   # loop radius
    detours: list                   # [(s, side)] intermediate points passed on a detour
    explicit: bool = False          # the path was given by hand
    adjacent: bool = True           # no real singular point lies between the base point and the target
    passed: list = field(default_factory=list)       # one entry per intermediate real singular point, see record()
    windings: list = field(default_factory=list)     # explicit paths: full turns around other singular points

    def describe(self) -> str:
        """One line for the log."""
        ds = ", ".join(f"{p['t'][0]:.6g}" + {1: "+i0", -1: "-i0", None: " (winding path)"}[p["side"]]
                       for p in self.passed)
        w = ", ".join(f"{x['turns']:+d} around {complex(*x['t']):.6g}" for x in self.windings)
        return (f"loop r={self.radius:.4g}" + (f", passes {ds}" if ds else "") + (f", turns {w}" if w else "")
                + (", explicit path" if self.explicit else ""))

    def record(self) -> dict:
        """The route as JSON-ready data.

        target     position [re, im] or "inf"
        adjacent   no real singular point lies between the base point and the target on the real
                   axis (always true for a target that is not real); then no side was chosen
        passed     intermediate real singular points in the order of the path:
                   t [re, im]; side +1 (above, t + i0), -1 (below, t - i0) or None (an explicit
                   path that winds around the point, `turns` = full turns relative to passing
                   above, counterclockwise); radius of the detour (None for explicit paths).  An
                   explicit path that ends on the far side of a real target passes the target
                   itself, which is then the last entry
        windings   explicit paths: full turns around any other singular point, relative to the
                   straight segment from the base point to the approach point
        half_plane sign of Im t of a target that is not real, else 0
        radius     loop radius
        explicit   the path was given by hand
        vertices   path from the base point to the approach point
        loop       number of corners and sense of rotation of the loop polygon"""
        inf = self.target == "inf"
        im = 0.0 if inf else self.target.imag
        return {"target": "inf" if inf else _pair(self.target), "adjacent": self.adjacent,
                "passed": [dict(p) for p in self.passed], "windings": [dict(w) for w in self.windings],
                "half_plane": (im > 0) - (im < 0), "radius": float(self.radius), "explicit": self.explicit,
                "vertices": [_pair(v) for v in self.path],
                "loop": {"corners": len(self.loop) - 1, "sense": "clockwise" if inf else "counterclockwise"}}


# ------------------------------------------------------------------------------ geometry
def _seg_dist(a: complex, b: complex, z: complex) -> float:
    ab = b - a
    if ab == 0:
        return abs(z - a)
    u = ((z - a) * ab.conjugate()).real / abs(ab) ** 2
    u = min(1.0, max(0.0, u))
    return abs(a + u * ab - z)


def _check_clear(vertices, sing, exclude=()):
    """No segment may pass through a singular point (within 1e-9 of the size of the segment's
    end points).  exclude: points around which the path was built with its own radius."""
    skip = set(exclude)
    for a, b in zip(vertices[:-1], vertices[1:]):
        size = max(abs(a), abs(b))
        for s in sing:
            dist = _seg_dist(a, b, s)
            if dist < (1e-15 if s in skip else 1e-9) * size:
                raise ValueError(f"path segment {a} -> {b} passes through the singular point {s}; "
                                 "give an explicit path")


def _nearest_other(s: complex, sing, extra=(0j,)) -> float:
    """Distance from s to the nearest other singular point (or point of `extra`).  Raises if
    another singular point cannot be told apart from s."""
    others = list(sing)
    if s in others:
        others.remove(s)                       # one copy: a second equal entry is a different point
    near = min([abs(s - x) for x in others], default=math.inf)
    if near <= RESOLUTION * abs(s):
        raise ValueError(f"two singular points near t = {s} are only {near:.3g} apart: too close to be resolved; "
                         "choose another line or an explicit path that avoids both")
    d = min([near] + [abs(s - x) for x in extra if x != s])
    return d if math.isfinite(d) else 1.0


def _turn(vertices, z: complex) -> float:
    """Continuous change of arg(t - z) along a polygon (z not on it)."""
    return sum(cmath.phase((b - z) / (a - z)) for a, b in zip(vertices[:-1], vertices[1:]) if a != b)


def _full_turns(x: float) -> int:
    n = round(x / (2 * math.pi))
    if abs(x / (2 * math.pi) - n) > 1e-3:
        raise ValueError(f"winding number {x / (2 * math.pi)} is not an integer")
    return n


def _between(sing, a: float, b: float) -> list:
    """Real singular points strictly between a and b, in the order from a to b."""
    u = 1.0 if b > a else -1.0
    return sorted([s for s in sing if s.imag == 0 and (s.real - a) * u > 0 and (b - s.real) * u > 0],
                  key=lambda s: (s.real - a) * u)


def _passages(verts, inter, sing, u: float, skip=()):
    """Side on which the polygon passes each real point of `inter` (u: direction of the target
    on the real axis), and full turns around the remaining singular points."""
    p, passed, windings = verts[-1], [], []
    for s in inter:
        end = cmath.phase((p - s) * u)                      # argument of p - s relative to the direction u
        n = _full_turns(_turn(verts, s) + u * math.pi - end)     # passing above: arg changes by end - u pi
        side = 1 if n == 0 else -1 if n == u else None
        e = {"t": _pair(s), "side": side}
        if side is None:
            e["turns"] = n
        passed.append(e)
    known = set(inter) | set(skip)
    for z in sing:
        if z in known:
            continue
        n = _full_turns(_turn(verts, z) - cmath.phase((p - z) / (verts[0] - z)))
        if n:
            windings.append({"t": _pair(z), "turns": n})
    return passed, windings


DEFAULT_SIDE_REASON = ("default: m^2 - i0 for a Euclidean base point (above the real axis beyond the base "
                       "point, below it behind); the base point was not tested")


BASE_POINT_RULE = ("default", "Euclidean base point")     # reasons of the planner that stand for default_side


def default_side(target) -> int:
    """Side used if none is given: +1 (above) for a point beyond the base point and for
    infinity, -1 (below) for a real point behind the base point (t < 0).  See the module text."""
    if isinstance(target, str):
        return 1
    z = complex(target)
    return -1 if z.imag == 0 and z.real < 0 else 1


def _check_args(side, sides, rho):
    if not 0 < rho < 1:
        raise ValueError(f"rho must lie between 0 and 1, not {rho}: a larger loop or detour can enclose other points")
    for s in [side] + list((sides or {}).values()):
        if s not in (1, -1):
            raise ValueError(f"side must be +1 or -1, not {s!r}")


# --------------------------------------------------------------------------------- routes
def route_to(target, sing, side=+1, sides=None, rho: float = 1 / 3, path=None,
             inf_direction: complex = 1.0) -> Route:
    """Construct the path from t = 0 to `target` and the loop around it.

    target: one of the points of `sing`, or "inf".
    sing:   list of complex positions of all finite singular points (real: imaginary part 0).
    side:   +1 / -1, side on which intermediate real singular points are passed.
    sides:  optional {index_in_sorted_intermediates: side} overrides.
    rho:    loop and detour radius as a fraction of the distance to the nearest other point.
    path:   explicit list of vertices from 0 to the approach point (overrides the default);
            the sides taken by it are worked out and reported in Route.passed.
    """
    sing = [complex(s) for s in sing]
    _check_args(side, sides, rho)
    if any(s == 0 for s in sing):
        raise ValueError("the base point t = 0 is a singular point")
    if path is not None and sides:
        raise ValueError("`sides` has no effect on an explicit path: give one or the other")
    if isinstance(target, str) and target == "inf":
        return _route_inf(sing, side, sides, rho, path, inf_direction)
    tk = complex(target)
    if tk not in sing:
        best = min(sing, key=lambda s: abs(s - tk), default=None)
        if best is None or abs(best - tk) > RESOLUTION * abs(best):
            raise ValueError(f"the target {tk} is not one of the singular points")
        tk = best
    r = rho * _nearest_other(tk, sing)
    real = tk.imag == 0
    inter = _between(sing, 0.0, tk.real) if real else []
    u = tk / abs(tk)
    if path is not None:
        verts = _explicit(path)
        last = verts[-1]
        if abs(abs(last - tk) - r) > 1e-9 * r:
            # put the approach point on the loop circle, along the last segment direction
            verts.append(tk + r * ((last - tk) / abs(last - tk) if last != tk else -u))
        _check_clear(verts, sing)
        detours = []
    elif real:
        verts, detours = _real_axis_path(0.0, tk.real, sing, side, sides, rho)
        verts.append(complex(tk.real - u.real * r))
        _check_clear(verts, sing, exclude=[s for s, _, _ in detours] + [tk])
    else:
        if sides:
            raise ValueError("`sides` has no effect for a target that is not real")
        verts = [0j, tk - u * r]
        _check_clear(verts, sing, exclude=[tk])
        detours = []
    p = verts[-1]
    th0 = cmath.phase(p - tk)
    loop = [tk + r * cmath.exp(1j * (th0 + 2 * math.pi * j / LOOP_VERTICES)) for j in range(LOOP_VERTICES)]
    loop[0] = p
    loop.append(p)
    return _finish(tk, verts, loop, r, detours, path is not None, inter, sing, u.real)


def _beyond(target, p, u) -> bool:
    """Approach point on the far side of a real target."""
    return target != "inf" and target.imag == 0 and (p - target).real * u > 0


def _explicit(path) -> list:
    verts = [complex(v) for v in path]
    if not verts or verts[0] != 0:
        raise ValueError("an explicit path must start at t = 0")
    return verts


def _finish(target, verts, loop, r, detours, explicit, inter, sing, u) -> Route:
    """Work out the sides actually taken and check them against the intended ones."""
    inf = target == "inf"
    far = explicit and _beyond(target, verts[-1], u)          # then the target itself is passed, too
    passed, windings = _passages(verts, inter + [target] * far, sing, u, skip=() if inf or explicit else (target,))
    if not explicit:
        if windings or [p["side"] for p in passed] != [sd for _, sd, _ in detours]:
            raise RuntimeError(f"internal error: the route to {target} is not on the intended sheet "
                               f"(passed {passed}, windings {windings})")
        for p, (_, _, rs) in zip(passed, detours):
            p["radius"] = rs
    else:
        for p in passed:
            p["radius"] = None
    for z in sing:
        want = -1 if inf else int(z == target)
        if _full_turns(_turn(loop, z)) != want:
            raise RuntimeError(f"internal error: the loop around {target} does not separate {z}")
    return Route(target, verts, loop, r, [(s, sd) for s, sd, _ in detours], explicit, not inter, passed, windings)


def _real_axis_path(a: float, b: float, sing, side, sides, rho):
    """Vertices from a to (before) b along the real axis with detours, and the detours as
    [(s, side, radius)]."""
    u = 1.0 if b > a else -1.0
    inter = _between(sing, a, b)
    bad = [k for k in (sides or {}) if k not in range(len(inter))]
    if bad:
        raise ValueError(f"`sides` refers to intermediate points {bad}, but only {len(inter)} are passed")
    verts = [complex(a)]
    detours = []
    for idx, s in enumerate(inter):
        sd = (sides or {}).get(idx, side)
        rs = rho * _nearest_other(s, sing, extra=(complex(a), complex(b)))
        verts += [s - u * rs, s + 1j * sd * rs, s + u * rs]
        detours.append((s, sd, rs))
    return verts, detours


def path_to_regular(b: float, sing, side=+1, sides=None, rho: float = 1 / 3):
    """Path from 0 to a regular real point b along the real axis.  Returns (vertices, passed)
    with `passed` as in Route.record()."""
    sing = [complex(s) for s in sing]
    _check_args(side, sides, rho)
    if any(abs(s - b) <= RESOLUTION * abs(b) for s in sing):
        raise ValueError(f"the end point t = {b} is a singular point")
    verts, detours = _real_axis_path(0.0, b, sing, side, sides, rho)
    verts.append(complex(b))
    _check_clear(verts, sing, exclude=[s for s, _, _ in detours])
    u = 1.0 if b > 0 else -1.0
    passed, windings = _passages(verts, _between(sing, 0.0, b), sing, u)
    if windings or [p["side"] for p in passed] != [sd for _, sd, _ in detours]:
        raise RuntimeError(f"internal error: the path to t = {b} is not on the intended sheet")
    for p, (_, _, rs) in zip(passed, detours):
        p["radius"] = rs
    return verts, passed


def _route_inf(sing, side, sides, rho, path, direction):
    Rmax = max([abs(s) for s in sing] + [1.0])
    R = 2.0 * Rmax
    u = complex(direction) / abs(complex(direction))
    inter = []
    if path is not None:
        verts = _explicit(path)
        if verts[-1] == 0:
            raise ValueError("an explicit path to infinity must leave t = 0")
        verts.append(verts[-1] / abs(verts[-1]) * R)
        # sides are defined for an approach point near the real axis
        if abs(verts[-1].imag) < 1e-9 * R:
            inter = _between(sing, 0.0, verts[-1].real)
        detours = []
    elif u.imag == 0:
        verts, detours = _real_axis_path(0.0, u.real * R, sing, side, sides, rho)
        verts.append(complex(u.real * R))
        inter = [s for s, _, _ in detours]
    else:
        verts, detours = [0j, u * R], []
    _check_clear(verts, sing, exclude=[s for s, _, _ in detours])
    p = verts[-1]
    th0 = cmath.phase(p)
    loop = [R * cmath.exp(1j * (th0 - 2 * math.pi * j / INF_VERTICES)) for j in range(INF_VERTICES)]
    loop[0] = p
    loop.append(p)
    return _finish("inf", verts, loop, R, detours, path is not None, inter, sing, 1.0 if p.real > 0 else -1.0)
