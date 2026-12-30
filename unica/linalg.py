"""Linear algebra at working precision on python-flint matrices.

Conversions between flint, mpmath and numpy; Gram matrices and their eigen-decomposition;
numerical ranks and the choice of independent rows.  All decisions (ranks, pivots) are taken at
working precision on matrices whose rows and columns have been brought to a common size, so that
they do not depend on the normalisation of the masters.  A decision that is not clear raises
`RankError`; it is never rounded to the nearest integer silently.

Accuracy: matrices are treated as midpoints; nothing here is a rigorous enclosure.  Functions that
decide a rank take `dps`, the number of digits to which the matrix was computed, and optionally
`noise`, the absolute error of the entries (a number, or an array of the shape of the matrix).
"""
from __future__ import annotations

import math

import flint
import mpmath as mp
import numpy as np
from flint import acb, acb_mat, arb, fmpz

from .speed import options

__all__ = ["RankError", "identity", "to_numpy", "log2_abs", "arb_to_mpf", "acb_to_mpc", "mp_to_arb", "mp_to_acb",
           "to_mpmath", "from_mpmath", "extra_precision", "gram", "eigh", "gram_eigh", "equilibrate",
           "numeric_rank", "independent_row_indices", "select_independent_rows"]


class RankError(RuntimeError):
    """A numerical rank is not clear, or fewer independent rows exist than requested."""


# ------------------------------------------------------------------------------ conversions
class extra_precision:
    """Context: flint precision set to `bits` (absolute number of bits)."""

    def __init__(self, bits: int):
        self.bits = int(bits)

    def __enter__(self):
        self.old = flint.ctx.prec
        flint.ctx.prec = self.bits
        return self.bits

    def __exit__(self, *exc):
        flint.ctx.prec = self.old


def _bits(dps: float) -> int:
    return int(dps * 3.3219280948873626) + 32


def identity(n: int) -> acb_mat:
    return acb_mat([[1 if i == j else 0 for j in range(n)] for i in range(n)]) if n else acb_mat(0, 0)


def arb_to_mpf(x: arb):
    """Exact conversion of the midpoint (independent of the mpmath precision)."""
    m, e = x.mid().man_exp()
    return mp.make_mpf(mp.libmp.from_man_exp(int(m), int(e)))


def acb_to_mpc(x: acb):
    return mp.make_mpc((arb_to_mpf(x.real)._mpf_, arb_to_mpf(x.imag)._mpf_))


def mp_to_arb(x) -> arb:
    """Conversion of an mpf, exact up to the current flint precision."""
    sign, man, exp, _ = mp.mpf(x)._mpf_ if not isinstance(x, mp.mpf) else x._mpf_
    if not man:
        return arb(0)
    return arb((fmpz(-int(man) if sign else int(man)), fmpz(int(exp)))).mid()


def mp_to_acb(z) -> acb:
    if isinstance(z, mp.mpc):
        return acb(mp_to_arb(z.real), mp_to_arb(z.imag))
    return acb(mp_to_arb(z))


def to_mpmath(M: acb_mat):
    out = mp.matrix(M.nrows(), M.ncols())
    for i, r in enumerate(M.tolist()):
        for j, x in enumerate(r):
            out[i, j] = acb_to_mpc(x)
    return out


def from_mpmath(M) -> acb_mat:
    return acb_mat([[mp_to_acb(M[i, j]) for j in range(M.cols)] for i in range(M.rows)])


def _log2_arb(x: arb) -> float:
    """log2 |midpoint|, without the range limits of double precision."""
    m, e = x.mid().man_exp()
    m = abs(int(m))
    if m == 0:
        return -math.inf
    b = m.bit_length()
    return (math.log2(m >> (b - 53)) + (b - 53) if b > 53 else math.log2(m)) + int(e)


def log2_abs(M: acb_mat) -> np.ndarray:
    """log2 |entry| (-inf for zero), for entries of any size."""
    n, m = M.nrows(), M.ncols()
    out = np.full((n, m), -np.inf)
    for i, r in enumerate(M.tolist()):
        for j, x in enumerate(r):
            a, b = _log2_arb(x.real), _log2_arb(x.imag)
            hi, lo = max(a, b), min(a, b)
            if hi > -math.inf:
                out[i, j] = hi if lo == -math.inf or hi - lo > 60 else hi + 0.5 * math.log2(1 + 4.0 ** (lo - hi))
    return out


def to_numpy(M: acb_mat) -> np.ndarray:
    """Double-precision copy of the midpoints (entries beyond the double range overflow)."""
    return np.array([[complex(e.mid()) for e in row] for row in M.tolist()], dtype=complex).reshape(M.nrows(), M.ncols())


def _scaled(M: acb_mat, r, c) -> acb_mat:
    """Entries M_ij 2^(r_i + c_j) (exact)."""
    pr = [acb(2) ** int(x) for x in r]
    pc = [acb(2) ** int(x) for x in c]
    return acb_mat([[x * pr[i] * pc[j] for j, x in enumerate(row)] for i, row in enumerate(M.tolist())]).mid()


# --------------------------------------------------------------------- Gram matrix, eigh
def gram(mats) -> acb_mat:
    """sum_X X^H X at the current precision (midpoints)."""
    G = None
    for X in mats:
        X = X.mid()
        if X.nrows() == 0:
            continue
        H = X.conjugate().transpose() * X
        G = H if G is None else G + H
    if G is None:
        n = mats[0].ncols()
        return acb_mat(n, n)
    return G.mid()


def _tridiagonalise(H: acb_mat, vectors: bool):
    """Householder reduction: H = U T U^H with T real, tridiagonal.  Returns (d, e, U or None)."""
    n = H.nrows()
    A = H
    U = identity(n) if vectors else None
    zero = arb(0)
    for k in range(n - 2):
        x = [A[i, k].mid() for i in range(k + 1, n)]
        tail = sum((abs(z) ** 2 for z in x[1:]), zero).mid()
        if tail == 0:
            continue
        norm = (abs(x[0]) ** 2 + tail).mid().sqrt().mid()
        a0 = abs(x[0]).mid()
        phase = (x[0] / a0).mid() if a0 != 0 else acb(1)
        v = list(x)
        v[0] = (x[0] + phase * norm).mid()
        beta = (1 / (norm * (norm + a0))).mid()              # H_v = 1 - beta v v^H
        V = acb_mat([[acb(0)]] * (k + 1) + [[z] for z in v])
        Vh = V.conjugate().transpose()
        p = ((A * V) * beta).mid()
        w = (p - V * ((Vh * p)[0, 0] * beta / 2)).mid()
        Wh = w.conjugate().transpose()
        L = acb_mat([[a, b] for (a,), (b,) in zip(V.tolist(), w.tolist())])
        R = acb_mat([Wh.tolist()[0], Vh.tolist()[0]])
        A = (A - L * R).mid()
        if vectors:
            U = (U - ((U * V) * beta) * Vh).mid()
    d = [A[i, i].real.mid() for i in range(n)]
    e, ph = [], [acb(1)]
    for i in range(n - 1):                                    # remove the phases of the off-diagonal
        z = A[i + 1, i].mid()
        a = abs(z).mid()
        e.append(a)
        ph.append((ph[-1] * (z / a)).mid() if a != 0 else ph[-1])
    if vectors:
        U = acb_mat([[u * ph[j] for j, u in enumerate(r)] for r in U.tolist()]).mid()
    return d, e, U


class _Rotations:
    """Real orthogonal matrix as rows of packed fixed-point integers; plane rotations act on rows."""

    def __init__(self, n: int, bits: int):
        self.n, self.p = n, bits
        self.W = W = 2 * bits + 8
        one = sum(1 << (W * j) for j in range(n))
        self.BI = fmpz(one * ((1 << (W - 1)) + (1 << (bits - 1))))
        self.MA = fmpz(one * ((1 << (W - bits)) - 1))
        self.BO = fmpz(one * (1 << (W - 1 - bits)))
        self.rows = [fmpz(1 << (bits + W * i)) for i in range(n)]

    def _fix(self, x: arb) -> fmpz:
        m, e = x.man_exp()
        e = int(e) + self.p
        m = fmpz(m)
        return m << e if e >= 0 else m >> (-e)

    def rotate(self, i: int, c: arb, s: arb):
        """rows (i, i+1) -> (c r_i - s r_{i+1}, s r_i + c r_{i+1})."""
        c, s = self._fix(c), self._fix(s)
        a, b = self.rows[i], self.rows[i + 1]
        p, BI, MA, BO = self.p, self.BI, self.MA, self.BO
        self.rows[i] = (((c * a - s * b + BI) >> p) & MA) - BO
        self.rows[i + 1] = (((s * a + c * b + BI) >> p) & MA) - BO

    def matrix(self) -> acb_mat:
        """The transposed matrix (columns = rotated rows)."""
        n, W, half = self.n, self.W, 1 << (self.W - 1)
        off = sum(half << (W * j) for j in range(n))
        mask = (1 << W) - 1
        M = [[None] * n for _ in range(n)]
        for k, r in enumerate(self.rows):
            x = int(r) + off
            for j in range(n):
                m = ((x >> (W * j)) & mask) - half
                M[j][k] = acb(arb((fmpz(m), fmpz(-self.p)))) if m else acb(0)
        return acb_mat(M)


def _tridiagonal_ql(d, e, vectors: bool):
    """Implicit QL iteration for a real symmetric tridiagonal matrix."""
    n = len(d)
    d, e = list(d), list(e) + [arb(0)]
    prec = flint.ctx.prec
    rot = _Rotations(n, prec) if vectors else None
    top = max([_log2_arb(x) for x in d + e] or [-math.inf])
    small = top - prec - 4                                    # negligible off-diagonal elements
    for l in range(n):
        for it in range(prec):
            m = l
            while m < n - 1 and _log2_arb(e[m]) > small:
                m += 1
            if m == l:
                break
            g = ((d[l + 1] - d[l]) / (2 * e[l])).mid()
            r = (g * g + 1).mid().sqrt().mid()
            g = (d[m] - d[l] + e[l] / (g + r if g >= 0 else g - r)).mid()
            s, c, p = arb(1), arb(1), arb(0)
            i = m - 1
            while i >= l:
                f, b = (s * e[i]).mid(), (c * e[i]).mid()
                r2 = (f * f + g * g).mid()
                if r2 == 0:
                    e[i + 1] = arb(0)
                    d[i + 1] = (d[i + 1] - p).mid()
                    e[m] = arb(0)
                    break
                r = r2.sqrt().mid()
                e[i + 1] = r
                s, c = (f / r).mid(), (g / r).mid()
                g = (d[i + 1] - p).mid()
                r = ((d[i] - g) * s + 2 * c * b).mid()
                p = (s * r).mid()
                d[i + 1] = (g + p).mid()
                g = (c * r - b).mid()
                if rot:
                    rot.rotate(i, c, s)
                i -= 1
            else:
                d[l] = (d[l] - p).mid()
                e[l] = g
                e[m] = arb(0)
        else:
            raise RuntimeError("QL iteration does not converge")
    return d, rot.matrix() if rot else None


def eigh(H: acb_mat, vectors: bool = True):
    """Eigenvalues (ascending, arb midpoints) and orthonormal eigenvectors (columns of an acb_mat,
    None if vectors=False) of a Hermitian matrix.  Householder reduction and implicit QL at the
    current precision; absolute errors are about 2^(-prec) times the norm of H."""
    n = H.nrows()
    if n == 0:
        return [], identity(0) if vectors else None
    H = ((H + H.conjugate().transpose()) / 2).mid()
    d, e, U = _tridiagonalise(H, vectors)
    d, Q = _tridiagonal_ql(d, e, vectors)
    order = sorted(range(n), key=lambda i: arb_to_mpf(d[i]))
    ev = [d[i] for i in order]
    if not vectors:
        return ev, None
    V = (U * Q).mid().tolist()
    return ev, acb_mat([[r[i] for i in order] for r in V])


def gram_eigh(mats, dps: int):
    """Eigenvalues (ascending, mpf) and orthonormal eigenvectors (columns of an acb_mat) of
    sum_X X^H X, computed with 2 dps + 20 digits.  Square roots of the eigenvalues are the singular
    values of the stacked matrices, with an absolute error of about 10^(-dps - 10) times the largest."""
    with extra_precision(max(2 * flint.ctx.prec, _bits(2 * dps + 20))):
        ev, V = eigh(gram(mats))
        return [arb_to_mpf(x) for x in ev], V


# ------------------------------------------------------------------- ranks, independent rows
def equilibrate(L: np.ndarray, sweeps: int = 40):
    """Integer exponents (r, c) such that L_ij + r_i + c_j (L = log2 of the sizes, -inf: absent)
    has maximum about 0 in every non-empty row and column."""
    n, m = L.shape
    r, c = np.zeros(n), np.zeros(m)
    fin = np.isfinite(L)
    ri, ci = fin.any(axis=1), fin.any(axis=0)
    if not ri.any():
        return r.astype(int), c.astype(int)
    lo = np.where(fin, L, np.inf)
    # geometric centring first (independent of the scaling of the input), then maxima to 1
    for _ in range(sweeps):
        X, Y = L + c, lo + c
        r[ri] = -0.5 * (X[ri].max(axis=1) + Y[ri].min(axis=1))
        X, Y = L + r[:, None], lo + r[:, None]
        c[ci] = -0.5 * (X[:, ci].max(axis=0) + Y[:, ci].min(axis=0))
    r[ri] = -(L + c)[ri].max(axis=1)
    c[ci] = -(L + r[:, None])[:, ci].max(axis=0)
    return np.round(r).astype(int), np.round(c).astype(int)


def _prepare(X: acb_mat, dps: float, noise):
    """Equilibrated copy of X without its noise entries, and log2 of the largest scaled error."""
    L = log2_abs(X)
    top = L.max() if L.size else -math.inf
    if not math.isfinite(top):
        return None, -math.inf
    if noise is None:
        N = np.full(L.shape, top - dps * math.log2(10))
    else:
        a = np.asarray(noise, dtype=float)
        with np.errstate(divide="ignore"):
            N = np.broadcast_to(np.log2(a), L.shape)
        N = np.maximum(N, L - dps * math.log2(10))            # never better than the working accuracy
    L = np.where(L > N + 7, L, -np.inf)                       # 7 bits: two digits above the noise
    if not np.isfinite(L).any():
        return None, -math.inf
    r, c = equilibrate(L)
    keep = np.isfinite(L)
    Y = _scaled(X, r, c).tolist()
    Y = acb_mat([[y if keep[i, j] else acb(0) for j, y in enumerate(row)] for i, row in enumerate(Y)])
    rows, cols = keep.any(axis=1), keep.any(axis=0)
    Ns = (N + r[:, None] + c)[np.ix_(rows, cols)]
    return Y, float(Ns.max())


_BLOCK_RANGE = 2.0 ** -20    # pivots of one block of the elimination, relative to its first one


def _double_pivots(A: np.ndarray, kmax: int):
    """Complete pivoting in double precision, as long as the pivots exceed _BLOCK_RANGE times the first one:
    (sizes, rows, columns)."""
    A = A.copy()
    size, rows, cols = [], [], []
    while len(size) < kmax:
        B = np.abs(A)
        i, j = np.unravel_index(int(np.argmax(B)), B.shape)
        x = float(B[i, j])
        if x == 0 or size and x < _BLOCK_RANGE * size[0]:
            break
        size.append(x)
        rows.append(int(i))
        cols.append(int(j))
        A = A - np.outer(A[:, j] / A[i, j], A[i])
        A[i] = 0
        A[:, j] = 0
    return size, rows, cols


def orthonormal_image(P: acb_mat, k: int, dps: int) -> acb_mat | None:
    """Orthonormal basis (columns) of the image of P, which has rank k: independent columns are orthonormalised
    in double precision and then by the iteration V -> V (3 - V^H V) / 2, which converges quadratically.  None if
    double precision does not give k clearly independent columns."""
    n, A = P.nrows(), to_numpy(P)
    if k == 0 or not np.isfinite(A).all():
        return None
    R, cols = A.copy(), []
    for _ in range(k):                                       # QR with column pivoting
        size = np.linalg.norm(R, axis=0)
        j = int(size.argmax())
        if size[j] < 1e-5 * np.linalg.norm(A, axis=0).max():
            return None
        q = R[:, j] / size[j]
        R = R - np.outer(q, q.conj() @ R)
        cols.append(j)
    B = np.linalg.qr(A[:, cols])[1]
    rows = P.tolist()
    with extra_precision(max(2 * flint.ctx.prec, _bits(2 * dps + 20))):
        V = (acb_mat([[r[j] for j in cols] for r in rows]) * acb_mat([[acb(complex(x)) for x in r] for r in np.linalg.inv(B)])).mid()
        for _ in range(8):
            G = (V.conjugate().transpose() * V).mid()
            off = np.abs(to_numpy(G - identity(k))).max()
            if not off < 1e-2:
                return None
            V = (V * (3 * identity(k) - G) * (acb(1) / 2)).mid()
            if off ** 2 * n < 10.0 ** (-min(2 * dps + 10, 300)):
                return V
    return None


def pivot_blocks(Y: acb_mat, limit: int | None = None):
    """Gaussian elimination with complete pivoting, in blocks: the pivots of a block are chosen in double precision
    on the present remainder, which is then reduced at working precision.  Yields (log2 sizes, rows, columns,
    remainder before the block)."""
    left = min(Y.nrows(), Y.ncols()) if limit is None else min(Y.nrows(), Y.ncols(), limit)
    while left > 0:
        L = log2_abs(Y)
        top = float(L.max())
        if not math.isfinite(top):
            return
        s = int(math.ceil(top))
        size, I, J = _double_pivots(to_numpy((Y * acb(2) ** (-s)).mid()), left)
        yield [math.log2(x) + s for x in size], I, J, Y
        left -= len(I)
        if left <= 0:
            return
        Z = eliminate(Y, I, J).tolist()
        for i in I:
            Z[i] = [acb(0)] * Y.ncols()
        for z in Z:
            for j in J:
                z[j] = acb(0)
        Y = acb_mat(Z)


def eliminate(Y: acb_mat, I, J) -> acb_mat:
    """Y - Y[:, J] Y[I, J]^-1 Y[I, :] (midpoints)."""
    rows = Y.tolist()
    P = acb_mat([[rows[i][j] for j in J] for i in I])
    U = P.solve(acb_mat([rows[i] for i in I]), algorithm="approx").mid()
    return (Y - acb_mat([[r[j] for j in J] for r in rows]) * U).mid()


def _pivots(Y: acb_mat, limit: int | None = None):
    """Gaussian elimination with complete pivoting: list of (log2 |pivot|, row), one entry per
    step until nothing is left (or `limit` steps are done)."""
    out = []
    if options.count:
        for size, I, _, _ in pivot_blocks(Y, limit):
            out += zip(size, I)
        return out
    kmax = min(Y.nrows(), Y.ncols())
    if limit is not None:
        kmax = min(kmax, limit)
    for _ in range(kmax):
        L = log2_abs(Y)
        i, j = np.unravel_index(int(np.argmax(L)), L.shape)
        if not math.isfinite(L[i, j]):
            break
        out.append((float(L[i, j]), int(i)))
        piv = Y[int(i), int(j)]
        rows = Y.tolist()
        col = acb_mat([[r[int(j)] / piv] for r in rows])
        Z = (Y - col * acb_mat([rows[int(i)]])).mid().tolist()
        Z[int(i)] = [acb(0)] * Y.ncols()
        for z in Z:
            z[int(j)] = acb(0)
        Y = acb_mat(Z)
    return out


def _rank_from_pivots(piv, nmax: int, noise: float, dps: float, what: str, wanted: int | None = None) -> int:
    """Number of pivots above the error level, demanding a clear gap."""
    dig = math.log2(10)
    size = max(1, nmax)
    tau = max(-0.5 * dps * dig, noise + 2 * math.log2(size) + 7)
    p = [x for x, _ in piv]
    k = sum(1 for x in p if x > tau)
    lo = p[k] if k < len(p) else -math.inf
    hi = p[k - 1] if k else 0.0
    if tau > -0.1 * dps * dig:
        raise RankError(f"{what}: the entries are not accurate enough to decide the rank "
                        f"(scaled error 10^{noise / dig:.1f})")
    if hi - max(lo, noise) < 0.15 * dps * dig:
        raise RankError(f"{what}: no clear gap in the pivots (10^{hi / dig:.1f} followed by "
                        f"10^{max(lo, noise) / dig:.1f} at {dps:g} digits); raise the precision")
    margin, floor = 0.1 * dps * dig, noise + 2 * math.log2(size) + 7
    near = [x for x in p if tau <= x < tau + margin or max(floor, tau - margin) < x <= tau]
    if near:
        raise RankError(f"{what}: pivot 10^{near[0] / dig:.1f} too close to the threshold 10^{tau / dig:.1f} "
                        f"at {dps:g} digits; raise the precision")
    if wanted is not None and k != wanted:
        raise RankError(f"{what}: {k} independent rows found, {wanted} expected")
    return k


def numeric_rank(X: acb_mat, dps: float, noise=None) -> int:
    """Rank of X, known to about `dps` digits.

    noise: absolute error of the entries (number or array); default 10^(-dps) times the largest
    entry.  Entries below the noise are zero; the rest is equilibrated (rows and columns), so the
    result does not depend on row or column scales as long as the noise is given in the same
    frame (or the entries stand clear of the default noise).  Pivots of a complete-pivoting
    elimination at working precision above 10^(-dps/2) and above the scaled noise count.
    Raises RankError if the pivots show no clear gap or one lies close to the threshold."""
    if X.nrows() == 0 or X.ncols() == 0:
        return 0
    with extra_precision(max(flint.ctx.prec, _bits(dps))):
        Y, ns = _prepare(X, dps, noise)
        if Y is None:
            return 0
        return _rank_from_pivots(_pivots(Y), max(Y.nrows(), Y.ncols()), ns, dps, "rank")


def independent_row_indices(X: acb_mat, rank: int, dps: float, noise=None) -> list:
    """Indices (ascending) of `rank` linearly independent rows of X, chosen by complete pivoting
    on the equilibrated matrix.  Raises RankError unless the rank of X is clearly `rank`."""
    if rank == 0:
        return []
    with extra_precision(max(flint.ctx.prec, _bits(dps))):
        Y, ns = _prepare(X, dps, noise)
        if Y is None:
            raise RankError(f"independent rows: 0 independent rows found, {rank} expected")
        piv = _pivots(Y, rank + 1)
        k = _rank_from_pivots(piv, max(Y.nrows(), Y.ncols()), ns, dps, "independent rows", rank)
    return sorted(i for _, i in piv[:k])


def select_independent_rows(X: acb_mat, rank: int, dps: float, noise=None) -> acb_mat:
    """`rank` linearly independent rows of X at full precision (see independent_row_indices)."""
    idx = independent_row_indices(X, rank, dps, noise)
    if not idx:
        return acb_mat(0, X.ncols())
    rows = X.tolist()
    return acb_mat([rows[i] for i in idx])
