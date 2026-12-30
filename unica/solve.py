"""Null space of the stacked conditions, normalisation by known values, held-out checks.

Procedure (fixed; all choices are recorded in the result):
  1. Stack all blocks of conditions (they act on I(0) of the common base point).
  2. Normalise every row to unit 2-norm; common column scaling D_j = 1 / max_i |R_ij| over ALL
     rows (never per block); normalise the rows again.  A column that is zero within the errors
     (a master that no condition constrains) is not scaled up.
  3. Gram matrix G = R^H R at 2*dps + 20 digits and its eigen-decomposition (unica.linalg).
     Singular values sigma_i = sqrt(lambda_i).
  4. Null dimension k = number of sigma_i below 10^(-theta * dps) (theta = 1/2); the gap
     between sigma_k and sigma_{k+1} is reported.  `NullSpace.flags` says when the count cannot
     be trusted (singular values close to the threshold, small gap, a column between signal and
     noise).  A count is only final when it is stable under a second precision and radius.
  5. I(0) = D W c, W the k null vectors; c from the known values.  The inputs must be reachable
     (not forced to zero by the conditions), must fix all k constants and must agree with the
     conditions; otherwise no values are returned.  Every other supplied value is a held-out check.

A block needs the attributes `matrix` (acb_mat), `label`, `kind`; an optional attribute `err` (array
of the shape of `matrix`, absolute errors) replaces the assumption that a column smaller than
10^(-dps/2) of the largest one is noise.  So does meta["frame_log2"] = d (option `noise`): then the entries of a
row are taken to be known to 10^(-dps) of its largest entry for the masters 2^(-d_j) I_j.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import flint
import mpmath as mp
import numpy as np
from flint import acb, acb_mat

from .linalg import (_bits, _log2_arb, arb_to_mpf, acb_to_mpc, eigh, extra_precision, gram, identity, log2_abs, pivot_blocks)
from .speed import options

__all__ = ["count", "free_constants", "NullSpace", "null_space", "normalise"]

_DIG = math.log2(10)
MARGIN = 0.125               # no singular value within 10^(+-MARGIN * dps) of the threshold
MIN_GAP = 0.25               # smallest trusted gap, in units of dps


@dataclass
class NullSpace:
    n: int
    nrows: int
    dim: int
    sv: list                           # singular values, ascending
    gap: float                         # log10(sigma_{k+1} / sigma_k)
    basis: list = field(repr=False)    # k vectors (mpc lists) in the original variables
    dps: int = 0
    real: bool = False
    flags: list = field(default_factory=list)       # reasons not to trust the count
    reach: list = field(default_factory=list, repr=False)   # per master: norm of its row in the scaled null basis

    @property
    def reliable(self) -> bool:
        """False if the gap is too small (or a column too close to the noise) to trust the count."""
        return not self.flags

    def summary(self) -> dict:
        lo = [f"{float(mp.log10(s)) if s > 0 else -math.inf:.1f}" for s in self.sv[: self.dim + 3]]
        return {"N": self.n, "conditions": self.nrows, "null_dim": self.dim,
                "gap_orders": round(self.gap, 1), "log10_sv_smallest": lo, "real": self.real,
                "reliable": self.reliable, "flags": list(self.flags)}


def _row_normalised(M: acb_mat):
    """Rows scaled to unit 2-norm, and log2 of the norms."""
    out, nrm = [], []
    for r in M.tolist():
        s = sum((x.real * x.real + x.imag * x.imag for x in r), flint.arb(0)).mid().sqrt().mid()
        nrm.append(_log2_arb(s))
        out.append([(x / s).mid() for x in r] if s > 0 else r)
    return acb_mat(out), np.array(nrm)


def _scaled_rows(blocks, n: int, noise_digits: float, dps: float):
    """Common column scaling D, the normalised rows of every block (None: no rows) at the current precision, and
    the list of flags on the scaling."""
    R, E = [], []
    for b in blocks:
        if b.matrix.nrows() == 0:
            R.append(None)
            E.append(None)
            continue
        M, nrm = _row_normalised(b.matrix.mid())
        R.append(M)
        err = getattr(b, "err", None)
        if err is not None:
            with np.errstate(divide="ignore"):
                err = np.log2(np.asarray(err, dtype=float)) - np.where(np.isfinite(nrm), nrm, 0)[:, None]
        elif getattr(b, "meta", {}).get("frame_log2") is not None:
            d = np.asarray(b.meta["frame_log2"], dtype=float)
            err = (log2_abs(M) + d).max(axis=1)[:, None] - d - dps * _DIG
        E.append(err)
    cm = np.full(n, -np.inf)                       # log2 of the column maxima, noise removed
    noise = np.full(n, -np.inf)
    big = [None if M is None else log2_abs(M) for M in R]
    top = max((float(L.max()) for L in big if L is not None), default=-math.inf)
    flags = []
    for L, err in zip(big, E):
        if L is None:
            continue
        if err is None:                            # no error estimate: compare with the largest entry
            sig = L > top - noise_digits * _DIG
            unclear = ~sig & (L > top - 0.75 * dps * _DIG)
        else:
            sig = L > err + 10
            unclear = ~sig & (L > err - 10)
        cm = np.maximum(cm, np.where(sig, L, -np.inf).max(axis=0))
        noise = np.maximum(noise, np.where(unclear, L, -np.inf).max(axis=0))
    weak = [j for j in range(n) if cm[j] == -math.inf and noise[j] > -math.inf]
    if weak:
        flags.append(f"masters {weak}: their coefficients in all conditions are 10^{(max(noise[weak]) - top) / _DIG:.0f} "
                     "or less of the largest ones; treated as unconstrained, but this may be a real condition "
                     "(normalise the masters or raise the precision)")
    if top == -math.inf:
        top = 0.0
    scale = [flint.arb(2) ** (-(cm[j] if cm[j] > -math.inf else top)) for j in range(n)]
    scale = [s.mid() for s in scale]
    return scale, [None if M is None else _row_normalised(acb_mat([[x * s for x, s in zip(r, scale)] for r in M.tolist()]))[0]
                   for M in R], flags


def _grams(blocks, n: int, real: bool, noise_digits: float, dps: float):
    """Common column scaling D and one normalised Gram matrix per block, at the current precision;
    and the list of flags on the scaling."""
    scale, R, flags = _scaled_rows(blocks, n, noise_digits, dps)
    Gs = []
    for M in R:
        if M is None:
            Gs.append(acb_mat(n, n))
            continue
        G = gram([M])
        Gs.append(acb_mat(G.real) if real else G)
    return scale, Gs, flags


class _Echelon:
    """Reduced basis of the rows seen so far: E with E[:, J] = 1.  Rows are added block by block; the size of a pivot
    is the size of the part of a (normalised) row that is new."""

    def __init__(self, n: int, dps: float, theta: float):
        self.n, self.E, self.J = n, None, []
        self.tau, self.margin, self.floor = -theta * dps * _DIG, MARGIN * dps * _DIG, -2 * dps * _DIG
        self.clear = True                          # no pivot close to the threshold

    @property
    def free(self) -> int:
        return self.n - len(self.J)

    def coordinates(self, M: acb_mat) -> acb_mat:
        """The coefficients of rows that lie in the row space."""
        return acb_mat([[r[j] for j in self.J] for r in M.tolist()])

    def add(self, M: acb_mat | None) -> float:
        """Add the rows of M; the gap in orders of magnitude between new directions and dependent rows."""
        if M is None or M.nrows() == 0:
            return 0.0
        for _ in range(2 if self.E is not None else 0):
            M = (M - self.coordinates(M) * self.E).mid()
        kept, lost = 0.0, self.floor
        for size, I, J, Y in pivot_blocks(M):
            k = sum(x > self.tau for x in size)
            self.clear &= all(abs(x - self.tau) > self.margin for x in size)
            if k:
                kept = min(kept, *size[:k])
                rows = Y.tolist()
                P = acb_mat([[rows[i][j] for j in J[:k]] for i in I[:k]])
                U = P.solve(acb_mat([rows[i] for i in I[:k]]), algorithm="approx").mid()
                if self.E is not None:
                    old = acb_mat([[r[j] for j in J[:k]] for r in self.E.tolist()])
                    U = acb_mat((self.E - old * U).mid().tolist() + U.tolist())
                self.E = U
                self.J += J[:k]
            if k < len(size):
                lost = max(lost, size[k])
                break
        return (kept - lost) / _DIG


def _real_rows(M, real: bool):
    """The rows; for a real solution vector their real and imaginary parts."""
    if M is None or not real:
        return M
    return acb_mat([[acb(x.real) for x in r] for r in M.tolist()] + [[acb(x.imag) for x in r] for r in M.tolist()])


def free_constants(blocks, n: int, dps: int, theta: float = 0.5, real: bool = False) -> tuple[int, bool]:
    """(number of free constants, no pivot was close to the threshold) by elimination; much cheaper than null_space,
    used to decide whether more points are needed."""
    with extra_precision(_bits(2 * dps + 20)):
        _, R, flags = _scaled_rows(blocks, n, theta * dps, dps)
        e = _Echelon(n, dps, theta)
        for M in R:
            e.add(_real_rows(M, real))
        return e.free, e.clear and not flags


def _count_by_elimination(blocks, n: int, dps: int, theta: float, real: bool, leave_one_out: bool):
    """The table of `count` from one elimination; None if a decision is not clear.

    A block k with rows L_k E (E: basis of the row space) is needed for as many directions as the matrix
    1 - L_k (sum_j L_j^H L_j)^-1 L_k^H has null vectors: these are the directions that no other block fixes."""
    _, R, flags = _scaled_rows(blocks, n, theta * dps, dps)
    if flags:
        return None
    R = [_real_rows(M, real) for M in R]
    e, seq, gap = _Echelon(n, dps, theta), [], 0.0
    for b, M in zip(blocks, R):
        gap = e.add(M) if M is not None else gap
        seq.append({"block": b.label, "kind": b.kind, "conditions": b.matrix.nrows(), "free_after": e.free, "gap_orders": round(gap, 1)})
    if not e.clear:
        return None
    out = {"N": n, "free": e.free if blocks else n, "sequence": seq}
    if leave_one_out and len(blocks) > 1:
        L = [None if M is None or not e.J else e.coordinates(M) for M in R]
        G = gram([x for x in L if x is not None]) if e.J else None
        loo = []
        for b, x in zip(blocks, L):
            lost = 0
            if x is not None:
                xh = x.conjugate().transpose()
                rest = (identity(x.nrows()) - x * G.solve(xh, algorithm="approx")).mid()
                for size, *_ in pivot_blocks(rest):
                    if any(abs(s - 2 * e.tau) < 2 * e.margin for s in size):
                        return None
                    lost += sum(s > 2 * e.tau for s in size)
                lost = x.nrows() - lost
            loo.append({"block": b.label, "kind": b.kind, "free_without": e.free + lost, "redundant": lost == 0})
        out["leave_one_out"] = loo
    return out


def _null_of_gram(G, D, n, m, dps, theta, real, flags=(), vectors=True) -> NullSpace:
    ev, V = eigh(G, vectors=vectors)
    with mp.workdps(2 * dps + 20):
        sv = [mp.sqrt(max(arb_to_mpf(x), mp.mpf(0))) for x in ev]
        thr = mp.mpf(10) ** (-theta * dps)
        k = sum(1 for s in sv if s < thr)
        tiny = mp.mpf(10) ** (-3 * dps)
        if 0 < k < n:
            gap = float(mp.log10(sv[k] / max(sv[k - 1], tiny)))
        elif k == 0:
            gap = float(-mp.log10(sv[0])) if sv[0] > 0 else math.inf
        else:
            gap = 0.0
        flags = list(flags)
        near = [s for s in sv if abs(mp.log10(max(s, tiny) / thr)) < MARGIN * dps]
        if near:
            flags.append(f"{len(near)} singular value(s) near the threshold 10^{-theta * dps:g}: "
                         + ", ".join(mp.nstr(s, 2) for s in near[:4]))
        if 0 < k < n and gap < MIN_GAP * dps:
            flags.append(f"gap of only {gap:.1f} orders between zero and non-zero singular values")
        basis, reach = [], []
        if vectors and k:
            W = [[V[j, i] for j in range(n)] for i in range(k)]
            basis = [[acb_to_mpc((w[j] * D[j]).mid()) for j in range(n)] for w in W]
            reach = [mp.sqrt(sum(abs(acb_to_mpc(w[j])) ** 2 for w in W)) for j in range(n)]
    return NullSpace(n, m, k, sv, gap, basis, dps, real, flags, reach)


def null_space(blocks, n: int, dps: int, theta: float = 0.5, real: bool = False) -> NullSpace:
    """Null space of the stacked conditions (see the module text).  Singular values below
    10^(-theta dps) count as zero.
    real=True: the solution vector is known to be real (Euclidean base point).  Then each
    complex row gives two real rows (real and imaginary part); equivalently G -> Re G."""
    m = sum(b.matrix.nrows() for b in blocks)
    with extra_precision(_bits(2 * dps + 20)):
        D, Gs, flags = _grams(blocks, n, real, theta * dps, dps)
        G = sum(Gs, acb_mat(n, n)).mid()
        return _null_of_gram(G, D, n, m, dps, theta, real, flags)


def count(blocks, n: int, dps: int, theta: float = 0.5, real: bool = False,
          leave_one_out: bool = True) -> dict:
    """Certificate of the count of free constants.

    "sequence": the number of free constants after adding the blocks one by one (in the
    given order), so the gain of each block is visible.
    "leave_one_out": the number of free constants without each block.  A block whose
    removal changes nothing is implied by the others: its rows are an independent test of
    the conditions.  A block whose removal raises the count from zero is the one that is
    incompatible with the rest.

    With the option `count` (unica.speed) the table comes from one elimination; "gap_orders" then compares the
    new directions of a block with its dependent rows.  If a decision is not clear, every entry is computed from
    the singular values."""
    with extra_precision(_bits(2 * dps + 20)):
        found = _count_by_elimination(blocks, n, dps, theta, real, leave_one_out) if options.count else None
        if found is not None:
            return found
        D, Gs, flags = _grams(blocks, n, real, theta * dps, dps)
        seq, G, m = [], acb_mat(n, n), 0
        for b, Gb in zip(blocks, Gs):
            G = (G + Gb).mid()
            m += b.matrix.nrows()
            ns = _null_of_gram(G, D, n, m, dps, theta, real, flags, vectors=False)
            seq.append({"block": b.label, "kind": b.kind, "conditions": b.matrix.nrows(),
                        "free_after": ns.dim, "gap_orders": round(ns.gap, 1)})
        out = {"N": n, "free": seq[-1]["free_after"] if seq else n, "sequence": seq}
        if leave_one_out and len(blocks) > 1:
            loo = []
            for k, b in enumerate(blocks):
                Gk = sum((g for i, g in enumerate(Gs) if i != k), acb_mat(n, n)).mid()
                ns = _null_of_gram(Gk, D, n, m - b.matrix.nrows(), dps, theta, real, flags, vectors=False)
                loo.append({"block": b.label, "kind": b.kind, "free_without": ns.dim,
                            "redundant": ns.dim == out["free"]})
            out["leave_one_out"] = loo
    return out


def normalise(ns: NullSpace, known: dict, checks: dict | None = None, dps: int | None = None,
              input_tol: float | None = None) -> dict:
    """Fix the null-space coefficients from known values {index: mpc}; compare with checks.

    Returned: "values" (None if the inputs do not determine the solution or contradict the
    conditions; then "note" says why), "input_residual" (largest relative misfit of an input),
    "input_conditioning" (ratio of the extreme singular values of the inputs' equations, rows
    normalised), "free" (constants left undetermined), "contradiction" (True if the inputs
    contradict the conditions or each other).

    An input whose component vanishes in the whole null space is forced to zero by the
    conditions: a non-zero value for it is a contradiction, zero is accepted and gives no
    information.  "Vanishes" means below 10^(-dps/2), with the option `noise` below 1000 times the estimated error
    of the null vectors: a small component of a master is not taken for zero.  input_tol: accepted relative misfit when there are more inputs than constants
    (default 10^(-dps/2), or the accuracy left by the gap and the conditioning if that is worse,
    but never more than 10^(-dps/4))."""
    dps = dps or ns.dps
    out = {"null_dim": ns.dim, "inputs": sorted(known), "values": None, "free": None,
           "input_residual": None, "input_conditioning": None, "contradiction": False}
    with mp.workdps(dps + 10):
        k = ns.dim
        if k == 0:
            out["note"] = "no solution besides zero: the conditions are inconsistent (null dimension 0)"
            return out
        reach = ns.reach or [mp.mpf(1)] * ns.n
        zero_thr = forced_thr = mp.mpf(10) ** (-mp.mpf(dps) / 2)
        if options.noise and k < ns.n and ns.sv and ns.sv[k] > 0:
            # error of a null vector: error of the rows, 10^(-dps) or what the "zero" singular values show, over the gap
            forced_thr = min(zero_thr, 1000 * max(mp.mpf(10) ** (-mp.mpf(dps)), ns.sv[k - 1]) / ns.sv[k])
        val = {i: mp.mpc(v) for i, v in known.items()}
        forced = [i for i in sorted(val) if reach[i] < forced_thr]
        bad = [i for i in forced if val[i] != 0]
        if bad:
            out["note"] = (f"the conditions force the known masters {bad} to zero, but non-zero values are given: "
                           "inputs and conditions contradict each other")
            out["input_residual"], out["contradiction"] = 1.0, True
            return out
        idx = [i for i in sorted(val) if i not in forced]
        if len(idx) < k:
            out["free"] = k - len(idx)
            out["note"] = f"{k} free constants but only {len(idx)} inputs" + \
                          (f" (the inputs for the masters {forced} are implied by the conditions)" if forced else "")
            return out
        rows, rhs = [], []
        for i in idx:
            r = [ns.basis[c][i] for c in range(k)]
            s = mp.sqrt(sum(abs(x) ** 2 for x in r))
            rows.append([x / s for x in r])
            rhs.append(val[i] / s)
        A, b = mp.matrix(rows), mp.matrix(rhs)
        U, S, V = mp.svd_c(A)
        S = [mp.re(S[j]) for j in range(k)]
        rank = sum(1 for s in S if s > S[0] * zero_thr)
        cond = S[0] / S[-1] if S[-1] > 0 else mp.inf
        out["input_conditioning"] = float(min(cond, mp.mpf("1e300")))
        if rank < k:
            out["free"] = k - rank
            out["note"] = (f"the {len(idx)} inputs fix only {rank} of {k} free constants "
                           "(their equations are linearly dependent)")
            return out
        y = U.H * b
        c = V.H * mp.matrix([y[j] / S[j] for j in range(k)])
        fit = A * c
        cn = mp.sqrt(sum(abs(c[j]) ** 2 for j in range(k)))
        res = max((abs(fit[a] - b[a]) / max(abs(b[a]), cn) if max(abs(b[a]), cn) > 0 else mp.mpf(0)
                   for a in range(len(idx))), default=mp.mpf(0))
        out["input_residual"] = float(res)
        # accuracy of the null vectors: size of the "zero" singular values against the next one
        noise = mp.mpf(10) ** (-dps)
        if ns.dim < ns.n and ns.sv:
            noise = max(noise, ns.sv[k - 1] / ns.sv[k])
        noise /= min(reach[i] for i in idx)
        tol = mp.mpf(input_tol) if input_tol is not None else \
            min(max(zero_thr, 1000 * noise * cond), mp.mpf(10) ** (-mp.mpf(dps) / 4))
        if res > tol:
            out["contradiction"] = True
            worst = max(range(len(idx)), key=lambda a: abs(fit[a] - b[a]) / max(abs(b[a]), cn))
            out["note"] = (f"the inputs contradict the conditions (relative misfit {mp.nstr(res, 3)}, largest for master "
                           f"{idx[worst]}; accepted: {mp.nstr(tol, 3)})")
            return out
        vals = [mp.fsum(ns.basis[j][i] * c[j] for j in range(k)) for i in range(ns.n)]
        out["values"] = vals
        if checks:
            rep = {}
            for i, v in checks.items():
                v = mp.mpc(v)
                err = abs(vals[i] - v) / max(abs(v), mp.mpf(10) ** (-dps))
                rep[i] = {"predicted": vals[i], "reference": v,
                          "digits": float(-mp.log10(err)) if err > 0 else float(dps)}
            out["checks"] = rep
    return out
