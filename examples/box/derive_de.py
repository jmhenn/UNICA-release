"""Differential equation of the one-loop box with massive internal lines and massless legs.

Everything is derived here, exactly, from relations valid for any one-loop integral.

    I(a1,a2,a3,a4; d) = int d^d k / (i pi^(d/2))  prod_i (m2 - q_i^2 - i0)^(-a_i),   d = 4 - 2 eps,
    q_i = k + r_i,   (r_1 - r_3)^2 = s,   (r_2 - r_4)^2 = t,   all neighbours (r_i - r_{i+1})^2 = 0,

    I = Gamma(a - d/2) / prod_i Gamma(a_i) * int dx delta(1 - sum x) prod x_i^(a_i - 1)
          * [m2 - s x1 x3 - t x2 x4]^(d/2 - a),          a = sum a_i        (positive for s, t < 0).

Relations used, with Y_ij = 2 m2 - (r_i - r_j)^2:
  (1) integration by parts, d/dk . q_j, for each line j of the graph:
        sum_i Y_ij a_i i^+ I = (a - d) I + sum_i a_i i^+ j^- I.
      Solved for i^+ I it lowers a; the recursion ends at integrals with all a_i <= 1.
      A pair of neighbouring lines has a singular Y; there the parameter integral gives
        I(a_i, a_j) = I(a_i + a_j)  (tadpole).
  (2) d/dm2 I = - sum_i a_i i^+ I.
  (3) d/ds I(d) = a1 a3 1^+ 3^+ I(d + 2)  and  d/dt I(d) = a2 a4 2^+ 4^+ I(d + 2),
      from the parameter integral.
  (4) I(d) = sum_i a_i i^+ I(d + 2), which gives the masters in d + 2 from those in d.

Run  `python derive_de.py`  to derive the DE, check it and write de.json next to this file;
`--check` compares with the stored file and writes nothing.
"""
import argparse
import json
from pathlib import Path

import mpmath as mp
import sympy as sp
from sympy.polys.fields import field

HERE = Path(__file__).resolve().parent
K, d, s, t, m2 = field("d,s,t,m2", sp.QQ)
R2 = {(0, 2): s, (1, 3): t}                       # (r_i - r_j)^2 for non-neighbours

# masters: line sets with all indices equal to one, in this order
MASTERS = {"T": (0,), "Bs": (0, 2), "Bt": (1, 3), "Cs": (0, 1, 2), "Ct": (0, 1, 3), "D": (0, 1, 2, 3)}
NAMES = list(MASTERS)


def _master_name(lines):
    """Master with the same parameter integral as the graph with the given lines."""
    if len(lines) == 4:
        return "D"
    if len(lines) == 1:
        return "T"
    ch = "s" if (0 in lines and 2 in lines) else "t"
    return {2: "B", 3: "C"}[len(lines)] + ch


def _add(acc, comb, c):
    for k, v in comb.items():
        acc[k] = acc.get(k, K(0)) + c * v
    return {k: v for k, v in acc.items() if v != 0}


_yinv = {}


def _inverse_Y(lines):
    if lines not in _yinv:
        Y = [[2 * m2 - (R2.get((min(i, j), max(i, j)), K(0))) for j in lines] for i in lines]
        n = len(lines)
        M = [row + [K(1) if i == j else K(0) for j in range(n)] for i, row in enumerate(Y)]
        for c in range(n):
            p = next(r for r in range(c, n) if M[r][c] != 0)
            M[c], M[p] = M[p], M[c]
            M[c] = [x / M[c][c] for x in M[c]]
            for r in range(n):
                if r != c and M[r][c] != 0:
                    M[r] = [x - M[r][c] * y for x, y in zip(M[r], M[c])]
        _yinv[lines] = [row[n:] for row in M]
    return _yinv[lines]


def reduce(a, dim, memo):
    """I(a; dim) as {master: coefficient}, by relation (1)."""
    a = tuple(a)
    if a in memo:
        return memo[a]
    lines = tuple(i for i in range(4) if a[i])
    if len(lines) == 2 and (lines[1] - lines[0]) % 2:              # neighbours
        out = reduce((a[lines[0]] + a[lines[1]], 0, 0, 0), dim, memo)
    elif all(a[i] == 1 for i in lines):
        out = {_master_name(lines): K(1)}
    else:
        i = next(i for i in lines if a[i] > 1)
        b = list(a)
        b[i] -= 1
        W, row, tot = _inverse_Y(lines), lines.index(i), sum(b)
        out = {}
        for col, j in enumerate(lines):
            w = W[row][col] / b[i]
            if w == 0:
                continue
            out = _add(out, reduce(b, dim, memo), w * (tot - dim))
            for k in lines:
                c = list(b)
                c[k] += 1
                c[j] -= 1
                out = _add(out, reduce(c, dim, memo), w * b[k])
    memo[a] = out
    return out


def _index(name):
    return [1 if i in MASTERS[name] else 0 for i in range(4)]


def _row(comb):
    return [comb.get(n, K(0)) for n in NAMES]


def _matmul(A, B):
    n = len(B)
    return [[sum((A[i][k] * B[k][j] for k in range(n)), K(0)) for j in range(n)] for i in range(len(A))]


def _inverse(M):
    n = len(M)
    A = [list(r) + [K(1) if i == j else K(0) for j in range(n)] for i, r in enumerate(M)]
    for c in range(n):
        p = next(r for r in range(c, n) if A[r][c] != 0)
        A[c], A[p] = A[p], A[c]
        A[c] = [x / A[c][c] for x in A[c]]
        for r in range(n):
            if r != c and A[r][c] != 0:
                A[r] = [x - A[r][c] * y for x, y in zip(A[r], A[c])]
    return [r[n:] for r in A]


def derive():
    """{variable: 6 x 6 matrix over Q(d, s, t, m2)} with dI/dx = A_x I."""
    low, up = {}, {}                                          # reductions in d and in d + 2

    def raised(a, i, dim, memo):
        b = list(a)
        b[i] += 1
        return reduce(b, dim, memo)

    A = {"s": [], "t": [], "m2": []}
    shift = []                                                # I(d) = shift . I(d + 2)
    for name in NAMES:
        a = _index(name)
        dm, sh = {}, {}
        for i in range(4):
            if a[i]:
                dm = _add(dm, raised(a, i, d, low), K(-1))
                sh = _add(sh, raised(a, i, d + 2, up), K(1))
        A["m2"].append(_row(dm))
        shift.append(_row(sh))
        for var, (i, j) in (("s", (0, 2)), ("t", (1, 3))):
            b = list(a)
            if a[i] and a[j]:
                b[i] += 1
                b[j] += 1
                A[var].append(_row(reduce(b, d + 2, up)))
            else:
                A[var].append([K(0)] * len(NAMES))
    inv = _inverse(shift)
    A["s"], A["t"] = _matmul(A["s"], inv), _matmul(A["t"], inv)
    return A


# ------------------------------------------------------------------------------- checks
def check_flat(A):
    """d_x A_y - d_y A_x + A_y A_x - A_x A_y = 0, exactly, for all pairs."""
    gens = {"s": s, "t": t, "m2": m2}
    vs = list(gens)
    for i, x in enumerate(vs):
        for y in vs[i + 1:]:
            P, Q = _matmul(A[y], A[x]), _matmul(A[x], A[y])
            for r in range(6):
                for c in range(6):
                    if A[y][r][c].diff(gens[x]) - A[x][r][c].diff(gens[y]) + P[r][c] - Q[r][c] != 0:
                        return False
    return True


def check_scaling(A):
    """s d_s + t d_t + m2 d_m2 = mass dimension / 2 = d/2 - (number of lines)."""
    for r, name in enumerate(NAMES):
        for c in range(6):
            e = s * A["s"][r][c] + t * A["t"][r][c] + m2 * A["m2"][r][c]
            if e != (d / 2 - len(MASTERS[name]) if r == c else 0):
                return False
    return True


def direct(point, eps, n=24):
    """All six masters from the parameter integrals at a point with s, t < 4 m2, F > 0.
    With x1, x3 = u a, u (1 - a) and x2, x4 = (1-u) b, (1-u)(1-b) the integrands are smooth;
    Gauss-Legendre with n nodes per dimension."""
    S, T, M = (mp.mpf(sp.Rational(str(point[v])).p) / sp.Rational(str(point[v])).q for v in ("s", "t", "m2"))
    e = mp.mpf(sp.Rational(str(eps)).p) / sp.Rational(str(eps)).q
    x, w = _gauss(n)
    ab = [y * (1 - y) for y in x]
    out = {"T": mp.gamma(e - 1) * M ** (1 - e)}
    for nm, X in (("s", S), ("t", T)):
        out["B" + nm] = mp.gamma(e) * mp.fsum(wa * (M - X * p) ** (-e) for p, wa in zip(ab, w))
        out["C" + nm] = mp.gamma(1 + e) * mp.fsum(
            wu * u * wa * (M - X * u * u * p) ** (-1 - e) for u, wu in zip(x, w) for p, wa in zip(ab, w))
    # the integrand depends on a, b only through a(1-a), b(1-b): use half of the nodes
    half = [(p, 2 * wa) for p, wa in zip(ab[: n // 2], w[: n // 2])]
    out["D"] = mp.gamma(2 + e) * mp.fsum(
        wu * u * (1 - u) * wa * wb * (M - S * u * u * p - T * (1 - u) ** 2 * q) ** (-2 - e)
        for u, wu in zip(x, w) for p, wa in half for q, wb in half)
    return [out[k] for k in NAMES]


def _gauss(n):
    """Nodes and weights of Gauss-Legendre on [0, 1] (n even), ascending order."""
    xs, ws = [], []
    for k in range(n):
        z = mp.cos(mp.pi * (k + mp.mpf(3) / 4) / (n + mp.mpf(1) / 2))
        for _ in range(100):
            p0, p1 = mp.mpf(1), z
            for j in range(2, n + 1):
                p0, p1 = p1, ((2 * j - 1) * z * p1 - (j - 1) * p0) / j
            dp = n * (z * p1 - p0) / (z * z - 1)
            dz = p1 / dp
            z -= dz
            if abs(dz) < mp.mpf(10) ** (-mp.mp.dps + 3):
                break
        xs.append((1 - z) / 2)
        ws.append(1 / ((1 - z * z) * dp * dp))
    return xs, ws


def check_numerically(A, eps="-1/1000", point=None, h="1/1000"):
    """Digits to which central differences of the parameter integrals satisfy the DE."""
    point = point or {"s": sp.Rational(-1), "t": sp.Rational(-2), "m2": sp.Rational(1)}
    e, h = sp.Rational(eps), sp.Rational(h)
    at = [4 - 2 * _mpf(e)] + [_mpf(point[v]) for v in ("s", "t", "m2")]                  # d, s, t, m2

    def poly(p):
        return mp.fsum(_mpf(c) * mp.fprod(z ** k for z, k in zip(at, mon)) for mon, c in p.terms())

    def ev(f):
        return poly(f.numer) / poly(f.denom) if f != 0 else mp.mpf(0)

    I0 = direct(point, eps)
    worst = 99.0
    for v in A:
        # sixth-order central difference
        f = {k: direct(dict(point, **{v: point[v] + k * h}), eps) for k in (-3, -2, -1, 1, 2, 3)}
        for r in range(6):
            D = (45 * (f[1][r] - f[-1][r]) - 9 * (f[2][r] - f[-2][r]) + (f[3][r] - f[-3][r])) / (60 * _mpf(h))
            rhs = mp.fsum(ev(A[v][r][c]) * I0[c] for c in range(6))
            err = abs(D - rhs) / (1 + abs(rhs))
            worst = min(worst, float(-mp.log10(err)) if err else 99.0)
    return worst


def _mpf(q):
    return mp.mpf(int(q.p if hasattr(q, "p") else q.numerator)) / int(q.q if hasattr(q, "q") else q.denominator)


def to_json(A):
    sym = {sp.Symbol("d"): 4 - 2 * sp.Symbol("eps")}

    def txt(f):
        return "0" if f == 0 else str(sp.factor(f.as_expr().subs(sym))).replace("**", "^")

    return {"comment": "One-loop box, equal internal masses, massless legs; d = 4 - 2 eps. Derived by derive_de.py; "
                       "masters with all indices one: tadpole, bubbles, triangles, box, normalised as there.",
            "vars": ["s", "t", "m2"], "masters": NAMES,
            "A": {v: [[txt(x) for x in row] for row in A[v]] for v in ("s", "t", "m2")}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare with de.json, write nothing")
    args = ap.parse_args()
    mp.mp.dps = 30
    A = derive()
    print("flat (exact):", check_flat(A))
    print("scaling (exact):", check_scaling(A))
    print(f"DE against parameter integrals (finite differences): {check_numerically(A):.1f} digits")
    if args.check:
        old = json.loads((HERE / "de.json").read_text())
        eps = (4 - sp.Symbol("d")) / 2
        same = all(K.from_expr(sp.sympify(old["A"][v][r][c].replace("^", "**")).subs(sp.Symbol("eps"), eps)) == A[v][r][c]
                   for v in A for r in range(6) for c in range(6))
        print("equal to de.json (exact):", same and old["masters"] == NAMES)
    else:
        (HERE / "de.json").write_text(json.dumps(to_json(A), indent=1) + "\n")


if __name__ == "__main__":
    main()
