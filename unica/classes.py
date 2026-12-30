"""Local exponent classes from the monodromy matrix, by spectral (Riesz) projectors.

Near a singular point t_k every solution is a sum over classes
    (t - t_k)^(f + a*eps) * (power series) * log^p (t - t_k),     f in Q/Z, a in Z.
The loop matrix M (counterclockwise around t_k, in the frame of the approach point) has the
eigenvalue mu(a, f) = exp(2 pi i (f + a eps)) on the class (a, f); its generalised eigenspace
is the space of local solutions of that class, and its nilpotent part (M - mu) on that space
is non-zero exactly when logarithms occur.  For generic eps (no (a - a') eps + f - f' in Z
for two candidate classes) the classes are separated by their eigenvalues, so the class of a
local solution is read off M alone: no local series, no Moser reduction, no decoding of
exact residue spectra.  This is the "class census".

The projector onto class c is the Riesz integral
    Pi_c = (1 / 2 pi i) \\oint_{|z - mu_c| = rho} (z - M)^(-1) dz,    rho = (separation) / 8.
The trapezoidal rule on K nodes gives the rational function 1 / (1 + ((M - mu_c)/rho)^K) of M,
i.e. a matrix that commutes with M and has eigenvalues close to 1 on the class and close to 0
(up to 8^-K) on the others.  A few nodes are enough: the iteration P -> 3 P^2 - 2 P^3 then
converges quadratically to the exact projector, also in the presence of Jordan blocks.

Self-checks (each failure raises CensusError):
  - tr Pi_c is an integer (the multiplicity), the multiplicities add up to N;
  - the eigenvalues found on the class are mu_c and not merely close to it: the traces of
    (M - mu_c) Pi_c and (M - mu_c)^2 Pi_c vanish;
  - the projectors add up to the identity;
  - no class outside the window |a| <= amax, up to 3 amax, has (almost) the same eigenvalue as a
    candidate; otherwise eps is refused.
The first moment and the sum of the projectors are also reported (Census.mu_error,
Census.closure_error): they measure the accuracy of the loop matrix.

Before the census M is balanced by an exact diagonal similarity D^-1 M D with powers of two
(Parlett-Reinsch, scipy.linalg.matrix_balance).  Feynman-integral bases in the F convention
mix entries over many orders of magnitude; without balancing the resolvent and the log test
lose that many digits.  Projectors are returned in the original frame, Pi = D Pi_b D^-1;
`Census.balanced` goes back to the balanced frame.
"""
from __future__ import annotations

import cmath
import math
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
import flint
from flint import acb, acb_mat

from .linalg import extra_precision, identity, log2_abs, to_numpy
from .speed import options
from .transport import maxabs

__all__ = ["ClassInfo", "Census", "census", "candidate_classes", "CensusError", "UndecidedError"]


class CensusError(RuntimeError):
    pass


class UndecidedError(CensusError):
    """A decision that more working digits can settle."""


@dataclass
class ClassInfo:
    a: int | Fraction                     # int when integral
    f: Fraction
    mu: complex
    mult: int
    log_order: int = 0                    # largest power of log (0: none)
    proj: acb_mat | None = field(default=None, repr=False)
    mu_exact: acb | None = field(default=None, repr=False)
    nil_noise: float | np.ndarray = 0.0   # absolute error of (M - mu) Pi in the balanced frame (number or entries)
    proj_noise: np.ndarray | None = field(default=None, repr=False)  # of Pi, entry by entry (option noise)


@dataclass
class Census:
    classes: list                         # ClassInfo, multiplicity > 0
    sep: float                            # minimal distance between candidate eigenvalues
    trace_error: float                    # max |tr Pi_c - round|
    M: acb_mat = field(repr=False, default=None)
    mu_error: float = 0.0                 # max |tr (M - mu_c) Pi_c| / mult: error of the eigenvalues of M
    closure_error: float = 0.0            # largest entry of sum_c Pi_c - 1 in the balanced frame
    scaling: list = field(repr=False, default=None)    # exponents d of the balancing D = diag(2^d)
    noise: float = 0.0                    # estimated relative error of M in the balanced frame

    def balanced(self, X: acb_mat) -> acb_mat:
        """D^-1 X D: a matrix in the frame of the approach point (such as a projector) in the
        balanced frame, where its entries are of comparable size and accuracy.  Ranks and
        independent rows should be decided there."""
        return _conjugate(X, self.scaling, -1)

    def nilpotent(self, c: "ClassInfo"):
        """((M - mu_c) Pi_c, noise): in the frame of the approach point, and the estimated absolute
        error of the entries of its balanced form."""
        with extra_precision(flint.ctx.prec + (0 if c.proj_noise is None else 64)):
            X = ((self.M - identity(self.M.nrows()) * c.mu_exact) * c.proj).mid()
        return X, c.nil_noise

    def table(self) -> list:
        return [{"a": c.a if isinstance(c.a, int) else str(c.a), "f": str(c.f), "mult": c.mult, "logs": c.log_order} for c in self.classes]

    def get(self, a, f=0):
        for c in self.classes:
            if c.a == Fraction(a) and c.f == Fraction(f):
                return c
        return None


def candidate_classes(eps: Fraction, amax: int, dmax: int, adenom: int = 1):
    """All (a, f, mu) with |a| <= amax, a a multiple of 1/adenom, and f = j/d, d <= dmax;
    and their minimal separation.  a is an int when integral, else a Fraction."""
    cands = _classes(eps, amax, dmax, adenom)
    sep = min(abs(x[2] - y[2]) for i, x in enumerate(cands) for y in cands[i + 1:])
    return cands, sep


def _classes(eps, amax, dmax, adenom) -> list:
    fr = sorted({Fraction(j, d) for d in range(1, dmax + 1) for j in range(d)})
    out = []
    for f in fr:
        for k in range(-amax * adenom, amax * adenom + 1):
            a = k // adenom if k % adenom == 0 else Fraction(k, adenom)
            th = float((f + a * Fraction(eps)) % 1)
            out.append((a, f, cmath.exp(2j * math.pi * th)))
    return out


def check_window(eps: Fraction, amax: int, dmax: int, adenom: int, cands, sep: float, factor: int = 3):
    """Refuse an eps for which a class outside the window (amax < |a| <= factor * amax, same f) has
    the same eigenvalue as a candidate, or one closer to it than half the smallest separation of
    the candidates: such a class would be taken for the candidate."""
    mus = np.array([c[2] for c in cands])
    for a, f, mu in _classes(eps, factor * amax, dmax, adenom):
        if abs(a) <= amax:
            continue
        k = int(np.argmin(abs(mus - mu)))
        if abs(mus[k] - mu) < 0.5 * sep:
            raise CensusError(f"eps = {eps} cannot separate the exponent classes: (a = {a}, f = {f}) outside the window "
                              f"has the same loop eigenvalue as (a = {cands[k][0]}, f = {cands[k][1]}), or almost.  Use an "
                              f"eps with a larger denominator (e.g. -1/1000) or smaller classes.amax / dmax / adenom")


def riesz(M: acb_mat, mu: complex, rho: float, K: int = 4, refine: bool = True):
    """Projector on the eigenvalues within rho of mu: trapezoidal rule on K nodes, refined by
    P -> 3 P^2 - 2 P^3.  Returns (P, trace before the refinement)."""
    n = M.nrows()
    I = identity(n)
    acc = None
    c = acb(mu.real, mu.imag)          # centre and radius need not be exact ...
    r = acb(rho)
    for k in range(K):
        w = (acb(2 * k + 1) / K).exp_pi_i()   # ... but the nodes must be exact roots of unity
        z = c + r * w
        try:
            term = (I * z - M).mid().solve(I) * (r * w)
        except ZeroDivisionError:
            raise CensusError("resolvent of the loop matrix cannot be computed: the matrix is too badly scaled "
                              "for this precision") from None
        acc = term if acc is None else acc + term
    P = (acc / K).mid()
    tr0 = complex(P.trace().mid())
    if not refine:
        return P, tr0
    last = math.inf
    for _ in range(60):
        P2 = (P * P).mid()
        d = (P2 - P).mid()
        size = maxabs(d)
        if not size < 0.5 * min(1e150, max(1.0, maxabs(P))) ** 2:
            raise CensusError("projector iteration does not converge: an eigenvalue lies near the edge of its circle")
        P = (P2 * 3 - (P2 * P) * 2).mid()
        if size == 0 or (size >= 0.1 * last and size < 1e-6):       # rounding level reached
            break
        last = size
    else:
        raise CensusError("projector iteration does not converge")
    return P, tr0


def spectral(P: acb_mat, dps: int, sharp: bool = False) -> acb_mat | None:
    """The projector next to the polynomial P of M, by P -> 3 P^2 - 2 P^3; P itself if P^2 = P holds to dps digits
    already (sharp: to rounding at the present precision).  None if the iteration does not converge.

    An interpolation polynomial with a power p below the length of a Jordan block has the right traces and the
    right sum over the classes, but it is not idempotent: this test is the only one that sees it."""
    last = math.inf
    for _ in range(12):
        P2 = (P * P).mid()
        x, size = maxabs((P2 - P).mid()), min(1e150, max(1.0, maxabs(P))) ** 2
        if x <= size * (2.0 ** (12 - flint.ctx.prec) if sharp else 10.0 ** (-dps)):
            return P
        if not math.isfinite(x) or x >= 0.5 * last and x < 1e-20:
            return P if x < 10.0 ** (-dps) * size else None
        last = x
        P = (P2 * 3 - (P2 * P) * 2).mid()
    return None


def _times(a: list, b: list) -> list:
    r = [acb(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            r[i + j] += x * y
    return r


def polynomial_projectors(Mb: acb_mat, eps: Fraction, cands, dps: int, max_power: int = 6) -> dict | None:
    """Projectors on the exponent classes as polynomials in the loop matrix: {index of the candidate: projector}.

    With mu_1 ... mu_C the candidates next to the double-precision eigenvalues and p the smallest power for
    which chi(M)^p = prod (M - mu_c)^p vanishes (to half the digits), the projector on class c is the
    polynomial that is 1 + O((x - mu_c)^p) at mu_c and O((x - mu)^p) at the others (Hermite interpolation):
    C p matrix products for all classes together, instead of a contour integral for each.
    None if no such power is found; then the contour integrals decide."""
    try:
        ev = _block_eigenvalues(Mb)
    except np.linalg.LinAlgError:
        return None
    mus, n = np.array([c[2] for c in cands]), Mb.nrows()
    idx = sorted({int(abs(mus - e).argmin()) for e in ev})
    close = min([1.0] + [abs(mus[i] - mus[j]) for i in idx for j in idx if i < j])
    with extra_precision(flint.ctx.prec + 64 + int(4 * max_power * len(idx) * max(0.0, -math.log2(close)))):
        mu = [exact_mu(cands[i][0], cands[i][1], eps) for i in idx]
        powers, size = [identity(n), Mb], [1.0, max(1.0, maxabs(Mb))]
        chi = [acb(1)]
        for m in mu:
            chi = _times(chi, [-m, acb(1)])
        full = [acb(1)]
        for p in range(1, max_power + 1):
            full = _times(full, chi)
            while len(powers) < len(full):
                k = len(powers)
                powers.append((powers[k // 2] * powers[k - k // 2]).mid())
                size.append(max(1.0, maxabs(powers[-1])))
            X = acb_mat(n, n)
            for c, W in zip(full, powers):
                X += W * c
            if maxabs(X.mid()) < 10.0 ** (-dps / 2) * max(size):
                break
        else:
            return None
        out = {}
        for i, m in zip(idx, mu):
            g = [acb(1)]
            for m2 in mu:
                if m2 is not m:
                    for _ in range(p):
                        g = _times(g, [-m2, acb(1)])
            t, c = [], list(g)                       # Taylor coefficients of g at m by synthetic division
            for _ in range(p):
                q, r = [], acb(0)
                for x in reversed(c):
                    r = r * m + x
                    q.append(r)
                t.append(q.pop())
                c = q[::-1] or [acb(0)]
            inv = [1 / t[0]]                         # of the inverse series
            for k in range(1, p):
                inv.append(-sum((t[j] * inv[k - j] for j in range(1, k + 1)), acb(0)) / t[0])
            h, b = [acb(0)], [acb(1)]
            for v in inv:
                h = [x + v * y for x, y in zip(h + [acb(0)] * (len(b) - len(h)), b)]
                b = _times(b, [-m, acb(1)])
            X = acb_mat(n, n)
            for c, W in zip(_times(g, h), powers):
                X += W * c
            out[i] = X.mid()
    return out


def _balance(M: acb_mat):
    """Exact diagonal similarity Mb = D^-1 M D, D = diag(d), d powers of two."""
    from scipy.linalg import matrix_balance
    n = M.nrows()
    Md = np.array([[abs(complex(e.mid())) for e in row] for row in M.tolist()])
    _, (scale, _) = matrix_balance(Md, permute=False, separate=True)
    d = [int(round(math.log2(x))) for x in scale]
    Mb = acb_mat([[M[i, j] * acb(2) ** (d[j] - d[i]) for j in range(n)] for i in range(n)])
    return Mb, d


def _conjugate(P: acb_mat, d, sign: int = 1) -> acb_mat:
    """D^sign P D^-sign, D = diag(2^d) (exact)."""
    n = P.nrows()
    return acb_mat([[P[i, j] * acb(2) ** (sign * (d[i] - d[j])) for j in range(n)] for i in range(n)])


def exact_mu(a, f: Fraction, eps: Fraction) -> acb:
    """exp(2 pi i (f + a eps)) at working precision."""
    th = f + a * Fraction(eps)
    return (acb(flint.fmpq(th.numerator, th.denominator)) * 2).exp_pi_i()


def _log_order(M: acb_mat, P: acb_mat, mu: acb, noise: float):
    """Nilpotency index - 1 of (M - mu) on the range of P (0 if no logarithms), and the noise level
    of (M - mu) P.  noise: relative error of M.  An error delta of M changes P by about
    |P|^2 delta / (separation) and (M - mu) P by about |P|^2 delta |M|; entries above 10^3 times
    that level are logarithms, below 10 times it they are zero, and in between the case is
    undecided (CensusError)."""
    n = M.nrows()
    Nm = ((M - identity(n) * mu) * P).mid()
    pn, mn = max(maxabs(P), 1e-300), max(1.0, maxabs(M))
    level = noise * pn * pn * mn
    X, lev, k = Nm, level, 0
    nn = max(1.0, maxabs(Nm))
    while True:
        x = maxabs(X)
        if x <= 10 * lev:
            return k, level
        if x < 1000 * lev:
            raise UndecidedError(f"logarithms cannot be decided: nilpotent part {x:.1e}, error level {lev:.1e}; "
                              "raise the precision")
        k += 1
        if k > n:
            raise CensusError("nilpotent part does not vanish: classes not separated")
        X = (Nm * X).mid()
        lev = lev * nn * pn


def _abs(X: acb_mat) -> np.ndarray:
    return np.exp2(log2_abs(X))


def _first_order_errors(Mb: acb_mat, projs, mus, E: np.ndarray, dps: int, max_power: int = 8) -> list:
    """[(error of P_c, error of (M - mu_c) P_c)] for every class, entry by entry, for an error dM of M with
    |dM| <= E: the first order in dM of the functions P_c and (M - mu_c) P_c of M, with absolute values taken.

    With R(z) = sum_c sum_k N_c^k P_c / (z - mu_c)^(k+1), N_c = M - mu_c, the change of h(M) is
    (1/2 pi i) oint h(z) R dM R dz, where h = 1 (for P_c) or z - mu_c on the class c and 0 on the others.  By residues
      dP_c = sum_k [N_c^k P_c dM A_k + A_k dM N_c^k P_c],  d(N_c P_c) = P_c dM P_c + the same with A_(k-1), k >= 1,
      A_k = sum_(c' != c, l) binom(-(l+1), k) (mu_c - mu_c')^(-(l+1)-k) N_c'^l P_c'."""
    n = Mb.nrows()
    I, tiny = identity(n), 10.0 ** (-dps)
    powers = []
    for P, mu in zip(projs, mus):
        N, X = (Mb - I * mu).mid(), [P]
        top = max(1.0, maxabs(P))
        while len(X) < max_power:
            Y = (N * X[-1]).mid()
            if maxabs(Y) <= tiny * top:
                break
            X.append(Y)
        powers.append(X)
    size = [[_abs(Y) for Y in X] for X in powers]
    out = []
    for c, (X, mu) in enumerate(zip(powers, mus)):
        eP, eN = np.zeros((n, n)), size[c][0] @ E @ size[c][0]
        A = []
        for k in range(len(X)):
            S = acb_mat(n, n)
            for c2, X2 in enumerate(powers):
                if c2 != c:
                    d = 1 / (mu - mus[c2])
                    for l, Y in enumerate(X2):
                        S += Y * ((-1) ** k * math.comb(l + k, k) * d ** (l + 1 + k))
            A.append(_abs(S.mid()))
            eP += size[c][k] @ E @ A[k] + A[k] @ E @ size[c][k]
            if k:
                eN += size[c][k] @ E @ A[k - 1] + A[k - 1] @ E @ size[c][k]
        out.append((eP, eN))
    return out


def _log_order_entrywise(X: acb_mat, E: np.ndarray, n: int) -> int:
    """Nilpotency index - 1 as in _log_order, X = (M - mu) P with errors E of its entries: a power of X is zero if no
    entry exceeds 10 times its error, and not zero if one exceeds 1000 times its error."""
    a, floor = _abs(X), 1e-300
    Y, y, err, k = X, a, E, 0
    while True:
        ratio = float((y / (err + floor)).max())
        if ratio <= 10:
            return k
        if ratio < 1000:
            raise UndecidedError(f"logarithms cannot be decided: nilpotent part at {ratio:.1e} times its error; raise the precision")
        k += 1
        if k > n:
            raise CensusError("nilpotent part does not vanish: classes not separated")
        Y = (X * Y).mid()
        err = a @ err + E @ y
        y = _abs(Y)


def _block_eigenvalues(Mb: acb_mat) -> np.ndarray:
    """Double-precision eigenvalues from the diagonal blocks of the block-triangular form given by
    the exact zeros of M (small blocks: less spreading of multiple eigenvalues)."""
    from scipy.sparse.csgraph import connected_components
    Md = to_numpy(Mb)
    nz = np.isfinite(log2_abs(Mb))
    _, lab = connected_components(nz, directed=True, connection="strong")
    out = []
    for b in range(lab.max() + 1):
        idx = np.nonzero(lab == b)[0]
        out += list(np.linalg.eigvals(Md[np.ix_(idx, idx)]))
    return np.array(out)


def unexplained(Mb: acb_mat, eps: Fraction, cands, rho: float, limit: int = 12) -> list:
    """Diagnostic for a failed census: eigenvalues exp(2 pi i theta) of the (balanced) loop
    matrix that are not within rho of a candidate.  Each entry gives theta (real part modulo 1,
    imaginary part) and the closest f + a*eps with f = j/d, d <= 8, and a a multiple of 1/4, |a| <= 16.  Uses
    double-precision eigenvalues, so entries of large Jordan blocks are only approximate."""
    try:
        ev = _block_eigenvalues(Mb)
    except np.linalg.LinAlgError:
        return ["eigenvalues not available"]
    fr = sorted({Fraction(j, d) for d in range(1, 9) for j in range(d)})
    av = [Fraction(k, 4) for k in range(-64, 65)]
    out = []
    for e in ev:
        if min(abs(e - c[2]) for c in cands) < rho or e == 0:
            continue
        th = cmath.log(e) / (2j * math.pi)
        best = min(((abs((th.real - float(f) - float(a) * float(eps) + 0.5) % 1.0 - 0.5), abs(a), f, a)
                    for f in fr for a in av),
                   key=lambda x: (round(x[0], 6), x[2].denominator * x[3].denominator, x[1]))
        out.append(f"theta={th.real % 1.0:.8f}{th.imag:+.2e}i ~ f={best[2]}, a={best[3]} (off by {best[0]:.1e})")
    return out[:limit]


def census(M: acb_mat, eps: Fraction, amax: int = 8, dmax: int = 4, dps: int = 50,
           keep_projectors: bool = True, prescreen: bool = True, adenom: int = 2, err=None) -> Census:
    """Decompose the loop matrix M into exponent classes (a, f): exponents f + a*eps modulo
    integers, with f = j/d (d <= dmax) and a a multiple of 1/adenom, |a| <= amax.
    err: estimated absolute error of the entries of M (array), used for the decision on
    logarithms; default 10^(-dps) relative to the largest entry of the balanced matrix."""
    n = M.nrows()
    eps = Fraction(eps)
    cands, sep = candidate_classes(eps, amax, dmax, adenom)
    if sep < 1e-6:
        raise CensusError(f"eps = {eps} makes two candidate classes (almost) resonant; "
                          "choose another eps or a smaller amax / dmax.  Safe: an eps whose denominator has a prime factor "
                          "above 4 amax adenom, such as -1/1009")
    check_window(eps, amax, dmax, adenom, cands, sep)
    Mb, d = _balance(M.mid())
    if options.noise and err is not None:
        # The radii left by the scaling must go: with inexact entries Arb rounds the midpoints of a product to about
        # the radius, whatever the precision, and the projectors then commute with Mb only to that accuracy.
        Mb = Mb.mid()
    noise = 10.0 ** (-dps)
    if err is not None:
        dd = np.array(d, float)
        E = np.asarray(err) * np.exp2(dd[None, :] - dd[:, None])
        noise = max(noise, float(E.max()) / max(1.0, maxabs(Mb)))
    rho = sep / 8.0
    # double-precision eigenvalues give the order in which the candidates are tried
    order, first = list(range(len(cands))), 0
    if prescreen:
        try:
            ev = _block_eigenvalues(Mb)
            dist = np.array([[abs(e - c[2]) for e in ev] for c in cands])
            near = {int(k) for k in dist.argmin(axis=0)}
            order = sorted(order, key=lambda k: (k not in near, dist[k].min()))
            first = len(near)
        except np.linalg.LinAlgError:
            pass
    classes, terr, merr, total, summed = [], 0.0, 0.0, 0, None
    I = identity(n)
    entrywise, projs = bool(options.noise) and err is not None, []
    known = (polynomial_projectors(Mb, eps, cands, dps) if options.projectors else None) or {}
    for pos, idx in enumerate(order):
        if pos >= first and total >= n:
            break
        a, f, mu = cands[idx]
        Pi = None
        if idx in known:
            with extra_precision(flint.ctx.prec + 64):
                Pi = spectral(known[idx], dps, entrywise)
        if Pi is not None:
            tr0 = complex(Pi.trace().mid())
        else:
            with extra_precision(flint.ctx.prec + 64 * entrywise):
                Pi, tr0 = riesz(Mb, mu, rho)
        tr = complex(Pi.trace().mid())
        m = int(round(tr.real))
        # tr0 is the trace of 1/(1 + ((M - mu)/rho)^4): off by more than n 8^-4 only if an
        # eigenvalue lies near the circle
        terr = max(terr, abs(tr - m))
        if abs(tr0 - m) > 0.05 + n * 8.0 ** -4:
            raise CensusError(f"eigenvalue of the loop matrix close to, but not at, the class a = {a}, f = {f} "
                              f"(trace {tr0:.3g}); unexplained eigenvalues: {unexplained(Mb, eps, cands, rho)}")
        if m == 0:
            continue
        if entrywise:                               # the exact projector of Mb, up to rounding at 64 more bits
            with extra_precision(flint.ctx.prec + 64):
                mux = exact_mu(a, f, eps)
        else:
            mux = exact_mu(a, f, eps)
        X = ((Mb - I * mux) * Pi).mid()
        m1, m2 = abs(complex(X.trace())) / m, abs(complex((X * X).trace())) / m
        merr = max(merr, m1)
        if m1 > 1e-6 * rho or m2 > (1e-3 * rho) ** 2:
            raise CensusError(f"the {m} eigenvalue(s) near the class a = {a}, f = {f} are not equal to it (mean offset {m1:.1e}, "
                              f"mean square {m2:.1e}): another exponent, eps, or a loop matrix of low accuracy.  "
                              f"Unexplained eigenvalues: {unexplained(Mb, eps, cands, 1e-3 * rho)}")
        # The error E of the entries of Mb changes these two numbers by up to sum |Pi_ij| E_ji / m and
        # 2 sum |X_ij| E_ji / m.  If that reaches the distance between classes, the test above says nothing:
        # eigenvalues of other classes may have merged with this one by rounding.
        Eabs = E if err is not None else np.full((n, n), 10.0 ** (-dps) * max(1.0, maxabs(Mb)))
        with np.errstate(over="ignore", invalid="ignore"):
            d1, d2 = (float((_abs(Y) * Eabs.T).sum()) / m for Y in (Pi, 2 * X))
        if not (d1 < rho and d2 < rho ** 2):
            raise CensusError(f"the eigenvalues near the class a = {a}, f = {f} are not determined by the loop matrix: its "
                              f"error moves them by up to {max(d1, math.sqrt(d2) if d2 >= 0 else math.inf):.1e}, the classes "
                              f"are {sep:.1e} apart.  Increase the precision")
        lo, lev = (0, 0.0) if entrywise else _log_order(Mb, Pi, mux, noise)
        classes.append(ClassInfo(a, f, mu, m, lo, _conjugate(Pi, d) if keep_projectors else None, mux, lev))
        if entrywise:
            projs.append(Pi)
        total += m
        summed = Pi if summed is None else summed + Pi
    if total != n or terr > 1e-8:
        raise CensusError(f"class census incomplete: multiplicities add up to {total} of {n} "
                          f"(trace error {terr:.2e}); increase amax/dmax/adenom, the precision, or check eps.  "
                          f"Unexplained eigenvalues: {unexplained(Mb, eps, cands, rho)}")
    closure = maxabs((summed - I).mid())
    if closure > 1e-8:
        raise CensusError(f"the class projectors do not add up to the identity (error {closure:.1e}): "
                          "loop matrix or projectors of insufficient accuracy")
    if entrywise:
        # no entry of M is taken to be known better than the working precision (dps + 9 digits) relative to the
        # largest one: err is an estimate for the series and does not see every rounding
        E = E + 2.0 ** (4 - flint.ctx.prec) * max(1.0, maxabs(Mb))
        for c, Pi, (eP, eN) in zip(classes, projs, _first_order_errors(Mb, projs, [c.mu_exact for c in classes], E, dps)):
            floor = 2.0 ** (-50 - flint.ctx.prec) * n * max(1.0, maxabs(Pi)) ** 2        # rounding in Pi
            c.proj_noise, c.nil_noise = eP + floor, eN + floor * max(1.0, maxabs(Mb))
            with extra_precision(flint.ctx.prec + 64):
                c.log_order = _log_order_entrywise(((Mb - I * c.mu_exact) * Pi).mid(), c.nil_noise, n)
    edge = [c for c in classes if abs(c.a) == amax]
    if edge:
        # eigenvalues only know a modulo the period of eps: a class outside |a| <= amax is
        # aliased onto a candidate, typically one at the edge of the window.
        raise CensusError(f"occupied class at the edge of the window (a = {edge[0].a}, amax = {amax}); "
                          "an exponent outside the window may be aliased onto it.  Increase amax "
                          "(and use an eps with a large denominator, e.g. -1/1000)")
    classes.sort(key=lambda c: (c.f, c.a))
    return Census(classes, sep, terr, M, merr, closure, d, noise)
