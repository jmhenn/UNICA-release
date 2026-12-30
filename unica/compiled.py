"""Compiled parts.  The C sources of this directory are compiled on first use and kept in a cache
directory; without a C compiler (or GMP headers) `library` returns None and the callers use Python.

    UNICA_BUILD_DIR   directory for the compiled files (default: ~/.cache/unica or the temporary directory)
    UNICA_CC          compiler (default: cc or gcc)

`series_loop` replaces the main loop of unica.kernel (option `compiled` of unica.speed)."""
from __future__ import annotations

import ctypes
import glob
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
import warnings
from functools import lru_cache
from pathlib import Path

import flint
import numpy as np
from flint import acb, acb_mat, arb, fmpz

from .speed import options

__all__ = ["library", "series_loop", "Digits", "unpack"]

I, P, D = ctypes.c_int, ctypes.c_void_p, ctypes.c_double


def _cpu() -> str:
    try:
        return next(x for x in open("/proc/cpuinfo") if x.startswith("flags"))
    except (OSError, StopIteration):
        return platform.processor()


spare = None                    # memory shared with the helper of unica.forks: the threads each process may use now


def threads() -> int:
    """Threads for a call of a kernel; the results do not depend on it."""
    return max(1, options.threads, spare[0] if spare is not None else 1)


@lru_cache(maxsize=None)
def _bundled_gmp() -> bool:
    """Make the symbols of the GMP library that python-flint brings visible (macOS wheels); True if there is one."""
    if platform.system() != "Darwin":
        return False
    for path in glob.glob(str(Path(flint.__file__).parent / ".dylibs" / "libgmp.*dylib")):
        ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
        return True
    return False


def _fallback_build(cc: str, source: Path, out: Path) -> bool:
    """macOS without OpenMP or GMP headers: build without OpenMP (one thread per process), with the prototypes of
    unica/_gmp_min.h, against the GMP library of python-flint.  Tried only after the normal build has failed."""
    if not _bundled_gmp():
        return False
    try:
        text = source.read_text().replace("#include <gmp.h>", '#include "_gmp_min.h"')
        r = subprocess.run([cc, "-O3", "-march=native", "-shared", "-fPIC", f"-I{source.parent}", "-x", "c", "-", "-o", str(out),
                            "-undefined", "dynamic_lookup"], input=text, capture_output=True, text=True)
    except OSError:
        return False
    return r.returncode == 0


@lru_cache(maxsize=None)
def library(name: str, flags: tuple = ("-lgmp",)):
    """The compiled source `name`.c as a ctypes library, or None."""
    source = Path(__file__).with_name(name + ".c")
    cc = os.environ.get("UNICA_CC") or shutil.which("gcc") or shutil.which("cc")
    try:
        text = source.read_bytes()
        key = hashlib.sha256(text + repr((flags, platform.machine(), _cpu(), flint.__version__)).encode()).hexdigest()[:16]
        folders = [os.environ["UNICA_BUILD_DIR"]] if os.environ.get("UNICA_BUILD_DIR") else \
            [Path.home() / ".cache" / "unica", Path(tempfile.gettempdir()) / f"unica_{os.getuid()}"]
        for folder in map(Path, folders):
            target = folder / f"{name}-{key}.so"
            if target.exists():
                _bundled_gmp()
                return ctypes.CDLL(str(target))
        if not cc:
            return None
        for folder in map(Path, folders):
            try:
                folder.mkdir(parents=True, exist_ok=True, mode=0o700)
                tmp = folder / f"{name}-{key}.{os.getpid()}.tmp"
                r = subprocess.run([cc, "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(source), "-o", str(tmp), *flags],
                                   capture_output=True, text=True)
                if r.returncode and _fallback_build(cc, source, tmp):
                    os.replace(tmp, folder / f"{name}-{key}.so")
                    return ctypes.CDLL(str(folder / f"{name}-{key}.so"))
                if r.returncode:
                    warnings.warn(f"{source.name} cannot be compiled, the Python code is used: {r.stderr[-300:]}")
                    return None
                os.replace(tmp, folder / f"{name}-{key}.so")
                return ctypes.CDLL(str(folder / f"{name}-{key}.so"))
            except PermissionError:
                continue
    except OSError as e:
        warnings.warn(f"{source.name}: {e}; the Python code is used")
    return None


class _Job(ctypes.Structure):
    _fields_ = [(x, I) for x in "n m ns L head npol nm ng real taper kcap".split()] + [("prec", D)] + [(x, P) for x in
                "nzp nzl gr gi up prev pole order ar ai br bi wr wi op oi ok vr vi ref sup start x0r x0i grp mr mi order_out tlast "
                "Sp Sm M ops".split()]


def _limbs(vals, L: int, sh: int) -> np.ndarray:
    """Integers v 2^sh as (sign word, L limbs)."""
    out, z, nb = bytearray(), (2).to_bytes(8, "little") + bytes(8 * L), 8 * L
    for v in vals:
        v = int(v)
        out += ((0 if v > 0 else 1).to_bytes(8, "little") + (abs(v) << sh).to_bytes(nb, "little")) if v else z
    return np.frombuffer(bytes(out) or bytes(8), dtype=np.uint64)


class Digits:
    """Matrix of integers with `bits` fractional bits, as limbs in two's complement."""

    def __init__(self, raw, bits: int):
        self.raw, self.w, self.bits = raw, raw.shape[-1], bits

    def ints(self) -> list:
        w, b, f = 8 * self.w, self.raw.tobytes(), int.from_bytes
        return [f(b[a:a + w], "little", signed=True) for a in range(0, len(b), w)]


def series_loop(K, kernel, pr, real, G, Gi, outs, af, bf, wf, e, f, weights, groups, K0, L_, hz, prec, threads: int = 1,
                X=None, support=None):
    """The recurrence of SeriesKernel._loop with the same arguments; K: the module unica.kernel.  X, support: the
    initial columns (n x m, _man pairs of real and imaginary parts) and their support instead of the unit matrix;
    then the sums hold S(+-1) X and there are no weights.  Returns the same
    tuple with Digits in place of packed rows, or None if the compiled code is not available or reports an error
    (an overflow of the fixed-point format, no convergence)."""
    lib = library("_ckern")
    if lib is None:
        return None
    n, ns, p, states = kernel.n, len(kernel.states), pr.p, kernel.states
    support = kernel.support if support is None else support
    m = support.shape[1]
    head = pr.W - 2 * p
    L = -(-(p + head + 1) // 64)
    F = 64 * L - head - 1
    sh = F - p
    units = e[:, None] + f[None, :]
    Kcap, keep = 3 * K0 + 60, []

    def ref(a, t=np.int32):
        a = np.ascontiguousarray(a, dtype=t) if t else a
        a = a if a.size else np.zeros(1, a.dtype)
        keep.append(a)
        return a.ctypes.data

    J = _Job(n=n, m=m, ns=ns, L=L, head=head, npol=len(af), real=int(real), taper=1, kcap=Kcap, prec=float(prec))
    ptr, ll, gr, gi = [0], [], [], []
    for q in range(ns):
        for l in sorted(states[q][2]):
            ll.append(l)
            gr.append(G[q][l])
            gi.append(Gi[q][l] if Gi is not None else 0)
        ptr.append(len(ll))
    try:
        G_, Gi_ = _limbs(gr, L, sh), _limbs(gi, L, sh)
    except OverflowError:                                    # digits too narrow for the coefficients
        return None
    J.nzp, J.nzl = ref(np.array(ptr)), ref(np.array(ll))
    J.gr, J.gi = ref(G_, None), ref(Gi_, None) if any(gi) else None
    J.up, J.pole = ref(kernel._up), ref(np.where(kernel._pole < 0, len(af) - 1, kernel._pole))
    J.prev = ref(np.where(kernel._pole >= 0, np.arange(ns), kernel._up))
    J.order = ref(np.concatenate(kernel._layers))
    for name, v in (("a", af), ("b", bf), ("w", wf)):
        setattr(J, name + "r", ref(_limbs([x[0] for x in v], L, sh), None))
        setattr(J, name + "i", ref(_limbs([x[1] for x in v], L, sh), None))
    op, oi, ok, vr, vi = [0], [], [], [], []
    for o in outs:
        for i, a, b in [(o, 0, 0)] if isinstance(o, int) else o or ():
            oi.append(i)
            ok.append(0 if isinstance(o, int) else 1)
            vr.append(a)
            vi.append(b)
        op.append(len(oi))
    J.op, J.oi, J.ok = ref(np.array(op)), ref(np.array(oi)), ref(np.array(ok))
    J.vr, J.vi = ref(_limbs(vr, L, sh), None), ref(_limbs(vi, L, sh), None)
    J.ref = ref(np.where(support, np.maximum(L_, units - K.MAX_SPREAD) - units, 0.0), np.float64)
    J.sup = ref(support, np.uint8)
    if X is None:
        J.start = ref(-np.diag(units).astype(float), np.float64)
    else:
        ex = (F - units).tolist()
        try:
            x0 = [_limbs([K._fix(x[c], ex[i][j]) for i, row in enumerate(X) for j, x in enumerate(row)], L, 0) for c in (0, 1)]
        except OverflowError:
            return None
        J.x0r, J.x0i = ref(x0[0], None), ref(x0[1], None)
    wts = weights(Kcap + 8) if weights else []
    if groups is None:
        groups, wts = [0] * n, [[ws] for ws in wts]
    J.nm, J.ng, J.grp, real_weights = len(wts), len(wts[0]) if wts else 1, ref(np.array(groups)), []
    if wts:
        fr, fi = [], []
        for per in wts:
            im = [K._fix(K._man(x.imag), F) for ws in per for x in ws]
            fr += [K._fix(K._man(x.real), F) for ws in per for x in ws]
            fi += im
            real_weights.append(not any(im))
        J.mr, J.mi = ref(_limbs(fr, L, 0), None), ref(_limbs(fi, L, 0), None)
    nk, tl, ops = np.zeros(m), np.zeros(m), np.zeros(m, np.int64)
    J.order_out, J.tlast, J.ops = ref(nk, None), ref(tl, None), ref(ops, None)
    Sp, Sm = (np.zeros((2, n, m, L), np.uint64) for _ in range(2))
    M = np.zeros((len(wts), 2, n, m, 2 * L), np.uint64)
    J.Sp, J.Sm, J.M = ref(Sp, None), ref(Sm, None), ref(M, None)
    if lib.unica_series(ctypes.byref(J), max(1, int(threads))) < 0:
        return None
    two = lambda A, b: [Digits(A[c], b) for c in (0, 1)]
    return (two(Sp, F), two(Sm, F), [(two(M[q], 2 * F), real and real_weights[q]) for q in range(len(wts))],
            int(nk.max()), float(tl.max()), units)


def unpack(parts, units, support, real: bool) -> acb_mat:
    """The matrix of a pair (real part, imaginary part) of Digits, at the present precision."""
    (n, m), b = support.shape, parts[0].bits
    re, im = parts[0].ints(), None if real else parts[1].ints()
    num = lambda x, e: arb((fmpz(x), fmpz(e))) if x else arb(0)
    out, zero = [], acb(0)
    for i in range(n):
        u, s, row = units[i].tolist(), support[i].tolist(), []
        for j in range(m):
            if not s[j]:
                row.append(zero)
            elif real:
                row.append(acb(num(re[i * m + j], u[j] - b)))
            else:
                row.append(acb(num(re[i * m + j], u[j] - b), num(im[i * m + j], u[j] - b)))
        out.append(row)
    return acb_mat(out)
