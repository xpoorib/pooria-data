"""Statistics, integration, optimisation and similarity against NumPy/SciPy."""
import numpy as np
import pytest
from scipy import integrate, optimize

from porrun import Program, arr, check, lit

USES = ("ND", "Stats", "Integrate", "Optimize", "Vectors", "Math", "JSON")


def num(prog, expr):
    return prog.value(f"[{expr}]")


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_statistics(seed):
    rng = np.random.default_rng(seed)
    data = rng.normal(5, 3, (40, 4))
    v = data[:, 0]
    edges = np.array([-5.0, 0.0, 2.5, 5.0, 10.0, 20.0])
    p = Program(USES)
    p.stmt(f"let m as NDArray be {arr(data)}.")
    p.stmt("let v as NDArray be ND.slice(m, \":,0\").")
    p.array("Stats.cov(m)")
    p.array("Stats.corr(m)")
    p.array("Stats.zscore(v)")
    p.array(f"ND.histogram(v, {arr(edges)})")
    p.array("ND.quantile_axis(m, 0.3, 0)")
    for q in (0.0, 0.1, 0.5, 0.77, 1.0):
        num(p, f"ND.quantile(v, {lit(q)})")
    num(p, "Stats.std(v)")
    p.stmt("let fit as Fit be Stats.linear_fit(v, ND.slice(m, \":,1\")).")
    p.value("[fit.slope, fit.intercept, fit.r2]")
    out = p.run()
    check(out[0], np.cov(data, rowvar=False), rtol=1e-11, atol=1e-12)
    check(out[1], np.corrcoef(data, rowvar=False), rtol=1e-11, atol=1e-12)
    check(out[2], (v - v.mean()) / v.std(ddof=1), rtol=1e-11, atol=1e-12)
    check(out[3], np.histogram(v, edges)[0], dtype=False)
    check(out[4], np.quantile(data, 0.3, axis=0), rtol=1e-13)
    for got, q in zip(out[5:10], (0.0, 0.1, 0.5, 0.77, 1.0)):
        assert got[0] == pytest.approx(np.quantile(v, q), rel=1e-13)
    assert out[10][0] == pytest.approx(v.std(ddof=1), rel=1e-12)
    slope, intercept = np.polyfit(v, data[:, 1], 1)
    r2 = np.corrcoef(v, data[:, 1])[0, 1] ** 2
    assert out[11] == pytest.approx([slope, intercept, r2], rel=1e-9)


INTEGRANDS = [
    ("Math.sin(t)", np.sin, 0.0, 3.0),
    ("Math.exp(0.0 - t * t)", lambda t: np.exp(-t * t), -5.0, 5.0),
    ("1.0 / (1.0 + 25.0 * t * t)", lambda t: 1 / (1 + 25 * t * t), -1.0, 1.0),
    ("Math.sqrt(t)", np.sqrt, 0.0, 1.0),
]


@pytest.mark.parametrize("src,f,a,b", INTEGRANDS)
def test_integration(src, f, a, b):
    fn = f"function(t as Num) as Num return {src}. end"
    x = np.sort(np.random.default_rng(1).uniform(a, b, 50))
    p = Program(USES)
    num(p, f"Integrate.quad({fn}, {lit(a)}, {lit(b)}, 0.0000000001)")
    num(p, f"Integrate.simpson({fn}, {lit(a)}, {lit(b)}, 100)")
    num(p, f"Integrate.trapezoid({arr(f(x))}, {arr(x)})")
    quad, simp, trap = (r[0] for r in p.run())
    assert quad == pytest.approx(integrate.quad(f, a, b, epsabs=1e-13)[0], abs=1e-8)
    grid = np.linspace(a, b, 101)
    assert simp == pytest.approx(integrate.simpson(f(grid), x=grid), rel=1e-12)
    assert trap == pytest.approx(integrate.trapezoid(f(x), x), rel=1e-12)


def test_solvers():
    p = Program(USES)
    p.stmt("function rosen(v as List[Num]) as Num\n  let a be 1.0 - v[0].\n"
           "  let b be v[1] - v[0] * v[0].\n  return a * a + 100.0 * b * b.\nend")
    num(p, "Optimize.bisect(function(t as Num) as Num return Math.cos(t) - t. end, 0.0, 1.0, 0.000000000001)")
    num(p, "Optimize.golden(function(t as Num) as Num return t * t * t * t - 3.0 * t. end, 0.0, 2.0, 0.00000001)")
    p.stmt("let m as Minimum be Optimize.nelder_mead(rosen, [-1.2, 1.0], 0.0000000001, 2000).")
    p.value("m.x")
    root, low, x = p.run()
    assert root[0] == pytest.approx(optimize.brentq(lambda t: np.cos(t) - t, 0, 1), abs=1e-11)
    assert low[0] == pytest.approx(0.75 ** (1 / 3), abs=1e-6)
    assert x == pytest.approx([1.0, 1.0], abs=1e-7)


@pytest.mark.parametrize("expr,message", [
    ("Optimize.bisect(function(t as Num) as Num return 1.0. end, 0.0, 1.0, 0.1)", "sign change"),
    ("Optimize.nelder_mead(function(v as List[Num]) as Num return v[0]. end, [0.0], 0.000001, 20)", "converge"),
    ("Integrate.quad(function(t as Num) as Num return 1.0 / t. end, 0.0, 1.0, 0.000001)", "not finite"),
    ("Integrate.simpson(function(t as Num) as Num return t. end, 0.0, 1.0, 3)", "even"),
])
def test_failures_raise(expr, message):
    p = Program(USES)
    p.stmt(f"print({expr}).")
    with pytest.raises(AssertionError, match=message):
        p.run()


def test_similarity():
    rng = np.random.default_rng(7)
    a, b = rng.normal(size=(5, 8)), rng.normal(size=(11, 8))
    unit = lambda m: m / np.linalg.norm(m, axis=1, keepdims=True)
    p = Program(USES)
    p.array(f"Vectors.cosine_matrix({arr(a)}, {arr(b)})")
    p.array(f"Vectors.top_k({arr(a[0])}, {arr(b)}, 4)")
    out = p.run()
    check(out[0], unit(a) @ unit(b).T, rtol=1e-12, atol=1e-12)
    check(out[1], np.argsort(-(unit(a[:1]) @ unit(b).T)[0], kind="stable")[:4], dtype=False)
