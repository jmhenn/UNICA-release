"""Changes from the code review of 25 December: chains for close poles, sparse rule, kernel guards.
The taper and the step store are off by default; their tests switch them on."""
import pytest
from flint import acb

from test_transport import CHAIN, GAUSS, MIXED, de_of, reference_step
from unica import compiled, kernel
from unica.kernel import KernelError, SeriesKernel
from unica.speed import configure
from unica.transport import Transporter, precision

# a pole of order 3 at 1, and a second true pole at distance 1e-7
CLOSE = [["eps/(t-1)^3+1/(t-3)", "1/((t-1)^2*(t-1-1/10^7))"], ["eps/(t-1-1/10^7)", "2/((t-1)^3*(t-1-1/10^7))+t"]]


@pytest.fixture
def python_loop(monkeypatch):
    """The Python loop; these tests look into it."""
    monkeypatch.setenv("UNICA_SPEED", "compiled=0")
    configure()
    yield
    monkeypatch.undo()
    configure()


def difference(X, Y):
    """Largest difference of two matrices relative to the largest entry."""
    n = X.nrows()
    top = max(float(abs(complex(X[i, j]))) for i in range(n) for j in range(n))
    return max(float((X[i, j] - Y[i, j]).abs_upper()) for i in range(n) for j in range(n)) / top


def series(A, c, h, dps=40, weights=None):
    with precision(dps) as prec:
        c, h = (acb(complex(x).real, complex(x).imag) for x in (c, h))
        k = SeriesKernel(de_of(A), prec)
        return k, k.run(c, h, radius=1, weights=weights)


@pytest.mark.parametrize("c, h", [(0.25, 0.2), (0.25 + 0.1j, 0.1 - 0.2j)])
def test_chain_of_close_poles(c, h, monkeypatch):
    k, new = series(CLOSE, c, h)
    assert max(map(len, k.chains)) == 4                               # orders 3 and 1 in one chain
    with precision(80):
        c1, h1 = (acb(complex(x).real, complex(x).imag) for x in (c, h))
        assert difference(new.plus, reference_step(de_of(CLOSE), c1, h1)) < 1e-39
        assert difference(new.minus, reference_step(de_of(CLOSE), c1, -h1)) < 1e-39
    # separate partial fractions: coefficients of size 1e21, and the double-precision estimate is lost
    monkeypatch.setattr(kernel, "CLUSTER", 0)
    measured, measure = [], SeriesKernel._measure
    monkeypatch.setattr(SeriesKernel, "_measure", lambda self, *a: measured.append(1) or measure(self, *a))
    k, far = series(CLOSE, c, h)
    assert max(map(len, k.chains)) == 3 and measured
    assert difference(far.plus, new.plus) < 1e-38 and difference(far.minus, new.minus) < 1e-38


@pytest.mark.parametrize("A", [MIXED, CHAIN, CLOSE])
@pytest.mark.parametrize("excess", [0, 60, 300])
@pytest.mark.parametrize("error", [None, 1.0, float("inf")])
def test_double_run_with_far_too_large_sizes(A, excess, error, monkeypatch):
    """Sizes too large by 2^excess: without a measurement the series would stop after a few orders.
    error: what the double run says about itself (None: nothing suspicious, 1: not converged)."""
    c, h = 0.25 + 0.1j, 0.1 - 0.2j
    weights = lambda K: [[acb(1) / (k + 1) for k in range(K)]]
    _, ref = series(A, c, h, dps=100, weights=weights)
    run = SeriesKernel._prerun

    def lost(self, *a):
        L, Z, S, noise = run(self, *a)
        x = 2.0 ** excess
        return L * x, Z * x, S + abs(L).max() * x, noise if error is None else error
    monkeypatch.setattr(SeriesKernel, "_prerun", lost)
    _, new = series(A, c, h, dps=100, weights=weights)
    assert abs(new.order - ref.order) <= 12
    with precision(100):
        for X, Y in zip([new.plus, new.minus, *new.sums], [ref.plus, ref.minus, *ref.sums]):
            assert difference(X, Y) < 1e-98


@pytest.mark.parametrize("A", [MIXED, CHAIN, CLOSE])
@pytest.mark.parametrize("double_run", [True, False])
@pytest.mark.parametrize("taper", [0, 8])
def test_overflow_of_a_digit_is_refused(A, double_run, taper, python_loop, monkeypatch):
    """Digits that are too narrow: refused, or the result is right.  Without the double run too."""
    monkeypatch.setattr(kernel, "TAPER", taper)
    c, h, dps = 0.25 + 0.1j, 0.1 - 0.2j, 100
    weights = lambda K: [[acb(1) / (k + 1) for k in range(K)]]
    _, ref = series(A, c, h, dps=dps, weights=weights)
    init, run = kernel._Packing.__init__, SeriesKernel._prerun
    if not double_run:                       # a double run that is lost: every comparison with it is void
        def lost(self, *a):
            L, Z, S, noise = run(self, *a)
            return L, Z, S + 1e3 * abs(L).max(), noise
        monkeypatch.setattr(SeriesKernel, "_prerun", lost)
    refused = 0
    for cut in range(0, 200, 16):
        monkeypatch.setattr(kernel._Packing, "__init__", lambda self, g, p, W, off=None: init(self, g, p, max(W - cut, p + 2), off))
        try:
            _, new = series(A, c, h, dps=dps, weights=weights)
        except KernelError:
            refused += 1
            continue
        with precision(dps):
            for X, Y in zip([new.plus, new.minus, *new.sums], [ref.plus, ref.minus, *ref.sums]):
                assert difference(X, Y) < 1e-98, cut
    assert 0 < refused < 13


def test_coefficients_get_more_bits_when_a_step_needs_them(monkeypatch):
    with precision(40) as prec:
        c, h = acb(0.25), acb(0.2)
        few, many = (SeriesKernel(de_of(CLOSE), prec, margin=m) for m in (0, 320))
        x, y = few.run(c, h, radius=1), many.run(c, h, radius=1)
        assert few.data_bits > prec and many.data_bits == prec + 320
        assert difference(x.plus, y.plus) < 1e-39 and difference(x.minus, y.minus) < 1e-39
        monkeypatch.setattr(kernel, "MAX_DATA_BITS", 1)
        with pytest.raises(KernelError, match="more than the coefficients carry"):
            SeriesKernel(de_of(CLOSE), prec, margin=0).run(c, h, radius=1)


@pytest.mark.parametrize("A", [GAUSS, MIXED, CHAIN, CLOSE])
@pytest.mark.parametrize("c, h", [(0.1, -0.2), (0.25 + 0.1j, 0.1 - 0.2j)])
@pytest.mark.parametrize("density", [0, 2])
def test_taper_changes_nothing(A, c, h, density, python_loop, monkeypatch):
    monkeypatch.setattr(kernel, "SPARSE_DENSITY", density)
    monkeypatch.setattr(kernel, "TAPER", 8)
    weights = lambda K: [[acb(1) / (k + 1) for k in range(K)]]
    packs, init = [], kernel._Packing.__init__
    monkeypatch.setattr(kernel._Packing, "__init__", lambda self, *a: packs.append(1) or init(self, *a))
    _, new = series(A, c, h, dps=100, weights=weights)
    n1 = len(packs)
    packs.clear()
    monkeypatch.setattr(kernel, "TAPER", 0)
    _, old = series(A, c, h, dps=100, weights=weights)
    assert n1 > len(packs) == 1 and (new.order, new.bits) == (old.order, old.bits)
    with precision(100):
        for X, Y in zip([new.plus, new.minus, *new.sums], [old.plus, old.minus, *old.sums]):
            assert difference(X, Y) < 1e-100


def test_comparison_sees_a_taper_with_too_few_bits(python_loop, monkeypatch):
    """Negative control: a slightly wrong margin is visible in the result, a very wrong one is refused."""
    _, old = series(MIXED, 0.1, -0.2, dps=100)
    monkeypatch.setattr(kernel, "TAPER", 8)
    monkeypatch.setattr(kernel, "TAPER_MARGIN", -20)
    _, new = series(MIXED, 0.1, -0.2, dps=100)
    with precision(100):
        assert 1e-120 < difference(new.plus, old.plus) < 1e-100
    monkeypatch.setattr(kernel, "TAPER_MARGIN", -60)
    with pytest.raises(KernelError):
        series(MIXED, 0.1, -0.2, dps=100)


def test_step_store(tmp_path, monkeypatch):
    monkeypatch.setenv("UNICA_STEP_STORE", str(tmp_path))
    path = [0, 0.5 + 0.4j, 1.5 + 0.4j]
    with precision(40):
        a = Transporter(de_of(GAUSS))
        x = a.propagate(path)
        files = sorted(a.store.folder.iterdir())
        assert a.nsteps == len(files) > 1 and {f.suffix for f in files} == {".step"}
        b = Transporter(de_of(GAUSS))
        y = b.propagate(path)
        assert b.nsteps == 0 and (x.err == y.err).all()
        assert all(p.real.mid().man_exp() == q.real.mid().man_exp() and p.imag.mid().man_exp() == q.imag.mid().man_exp()
                   for r, s in zip(x.T.tolist(), y.T.tolist()) for p, q in zip(r, s))
        # a claim left by a process that is gone does not block the next one
        files[0].unlink()
        files[0].with_suffix(".lock").write_text(f"{a.store.me.split()[0]} 2147483000")
        c = Transporter(de_of(GAUSS))
        c.propagate(path)
        assert c.nsteps == 1 and not list(a.store.folder.glob("*.lock"))
        assert Transporter(de_of(GAUSS, eps="-1/500")).store.folder != a.store.folder
    with precision(50):
        assert Transporter(de_of(GAUSS)).store.folder != a.store.folder



@pytest.mark.skipif(compiled.library("_ckern") is None, reason="no C compiler")
@pytest.mark.parametrize("A", [GAUSS, MIXED, CHAIN, CLOSE])
@pytest.mark.parametrize("c, h", [(0.25, 0.2), (0.25 + 0.1j, 0.1 - 0.2j)])
@pytest.mark.parametrize("dps", [16, 100])
def test_compiled_loop_agrees_with_python(A, c, h, dps, python_loop, monkeypatch):
    weights = lambda K: [[acb(1) / (k + 1) for k in range(K)], [acb(0, 1) / (k + 2) for k in range(K)]]
    _, old = series(A, c, h, dps=dps, weights=weights)
    calls, loop = [], compiled.series_loop
    monkeypatch.setattr(compiled, "series_loop", lambda *a: calls.append(loop(*a)) or calls[-1])
    configure("off")
    monkeypatch.setenv("UNICA_SPEED", "compiled=1")
    configure()
    _, new = series(A, c, h, dps=dps, weights=weights)
    assert calls and calls[0] is not None
    with precision(dps):
        for X, Y in zip([new.plus, new.minus, *new.sums], [old.plus, old.minus, *old.sums]):
            assert difference(X, Y) < 10.0 ** (-dps)


def test_no_compiler(monkeypatch, tmp_path):
    monkeypatch.setenv("UNICA_CC", str(tmp_path / "no_such_compiler"))
    monkeypatch.setenv("UNICA_BUILD_DIR", str(tmp_path / "empty"))
    compiled.library.cache_clear()
    try:
        with pytest.warns(UserWarning):
            assert compiled.library("_ckern") is None
        series(GAUSS, 0.25, 0.2)
    finally:
        compiled.library.cache_clear()
