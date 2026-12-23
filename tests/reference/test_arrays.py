"""Differential tests of NDArray operations against NumPy."""
import warnings

import numpy as np
import pytest

from porrun import Program, arr, check, lit

warnings.filterwarnings("ignore", category=RuntimeWarning)
EPS = 4e-15


def inputs(rng, shape, dtype):
    if dtype == "bool":
        return rng.integers(0, 2, shape).astype(bool)
    if dtype == "int64":
        return rng.integers(-20, 21, shape).astype(np.int64)
    return (rng.standard_normal(shape) * 3).astype(dtype)


def test_binary_and_broadcasting():
    rng = np.random.default_rng(1)
    ops = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.true_divide,
           "minimum": np.minimum, "maximum": np.maximum, "eq": np.equal, "ne": np.not_equal,
           "lt": np.less, "le": np.less_equal, "gt": np.greater, "ge": np.greater_equal}
    shapes = [((3, 4), (3, 4)), ((3, 1), (1, 4)), ((4,), (3, 4)), ((2, 1, 3), (4, 1)),
              ((), (2, 3)), ((0, 3), (1, 3)), ((2, 3, 4), ())]
    dtypes = ["float64", "float32", "int64", "bool"]
    p, want = Program(), []
    for name, fn in ops.items():
        for k, (sa, sb) in enumerate(shapes):
            da, db = dtypes[(k + len(name)) % 4], dtypes[(k * 3) % 4]
            if name in ("add", "sub", "mul", "div", "minimum", "maximum") and da == db == "bool":
                da = "int64"  # NumPy's bool arithmetic is logical; ours promotes to i64
            a, b = inputs(rng, sa, da), inputs(rng, sb, db)
            if a.ndim == 0 or b.ndim == 0:
                a, b = np.asarray(a, dtype=da), np.asarray(b, dtype=db)
            res = fn(a, b)
            if name == "div" and {da, db} <= {"int64", "bool"}:
                res = res.astype(np.float64)
            if "bool" in (da, db) and "float32" in (da, db) and res.dtype.kind == "f":
                res = res.astype(np.float32)
            p.array(f"ND.{name}({arr(a)}, {arr(b)})")
            want.append((res, f"{name} {sa}{da} {sb}{db}"))
    for got, (res, name) in zip(p.run(), want):
        check(got, res, rtol=2e-7 if res.dtype == np.float32 else EPS, name=name)


def test_strided_views():
    """Kernels must agree on non-contiguous (sliced, reversed, transposed) inputs."""
    rng = np.random.default_rng(2)
    a, b = inputs(rng, (6, 7), "float64"), inputs(rng, (7, 6), "float64")
    views = [
        ('ND.slice(A, "::2, 1:6")', a[::2, 1:6]),
        ('ND.slice(A, "::-1, ::-3")', a[::-1, ::-3]),
        ("ND.transpose(A)", a.T),
        ('ND.slice(A, "-2")', a[-2]),
        ('ND.slice(A, "..., 3")', a[..., 3]),
        ('ND.slice(A, "4:1:-1, :")', a[4:1:-1, :]),
        ('ND.slice(A, "10:, :2")', a[10:, :2]),
        ('ND.reshape(ND.transpose(A), [3, -1])', a.T.reshape(3, -1)),
        ('ND.slice(ND.transpose(A), "1:4, ::2")', a.T[1:4, ::2]),
    ]
    p, want = Program(), []
    p.stmt(f"let A as NDArray be {arr(a)}.")
    p.stmt(f"let B as NDArray be {arr(b)}.")
    for expr, ref in views:
        p.array(expr)
        want.append(ref)
        p.array(f"ND.mul({expr}, {expr})")
        want.append(ref * ref)
        if ref.ndim:
            p.array(f"ND.sum_axis({expr}, 0)")
            want.append(np.sum(ref, axis=0))
    p.array("ND.add(A, ND.transpose(B))")
    want.append(a + b.T)
    p.array('ND.add(ND.slice(A, "::-1"), ND.slice(A, ":, :1"))')
    want.append(a[::-1] + a[:, :1])
    for i, (got, ref) in enumerate(zip(p.run(), want)):
        check(got, ref, rtol=1e-13, atol=1e-13, name=f"view case {i}")


def test_views_share_memory_and_assignment():
    a = np.arange(12).reshape(3, 4)
    p = Program()
    p.stmt(f"let A as NDArray be {arr(a)}.")
    p.stmt('let V as NDArray be ND.slice(A, "1:, ::2").')
    p.stmt("let C as NDArray be ND.copy(V).")
    p.stmt('ND.put(V, "0", 100.0).')
    p.array("A")
    p.array("C")
    p.stmt('ND.assign(ND.slice(A, "1:"), ND.slice(A, ":-1")).')  # overlapping
    p.array("A")
    got = p.run()
    ref = a.copy()
    copied = ref[1:, ::2].copy()
    ref[1:, ::2][0] = 100
    check(got[0], ref)
    check(got[1], copied)
    ref[1:] = ref[:-1].copy()
    check(got[2], ref)


def test_unary():
    rng = np.random.default_rng(3)
    funcs = {"neg": np.negative, "abs": np.abs, "sign": np.sign, "sqrt": np.sqrt, "exp": np.exp,
             "log": np.log, "log2": np.log2, "log10": np.log10, "sin": np.sin, "cos": np.cos,
             "tan": np.tan, "floor": np.floor, "ceil": np.ceil, "round": np.round}
    x = np.concatenate([rng.standard_normal(20) * 4, [0.0, -0.0, 0.5, 1.5, 2.5, -2.5, np.inf, np.nan]])
    p, want = Program(), []
    for name, fn in funcs.items():
        p.array(f'ND.apply("{name}", {arr(x)})')
        want.append(fn(x))
    ints = np.array([-3, 0, 7])
    for name in ("neg", "abs", "sign", "floor"):
        p.array(f'ND.apply("{name}", {arr(ints)})')
        want.append(funcs[name](ints).astype(np.int64))
    p.array(f'ND.apply("sqrt", {arr(np.array([1, 4, 9]))})')
    want.append(np.array([1.0, 2.0, 3.0]))
    for got, ref in zip(p.run(), want):
        check(got, ref, rtol=1e-15)


def test_reductions():
    rng = np.random.default_rng(4)
    a = rng.standard_normal((3, 4, 5)) * 10
    holes = a.copy()
    holes[rng.random(a.shape) < 0.2] = np.nan
    ints = rng.integers(-5, 6, (4, 6))
    p, want = Program(), []
    fns = {"sum": np.sum, "prod": np.prod, "min": np.min, "max": np.max, "mean": np.mean,
           "argmin": np.argmin, "argmax": np.argmax}
    for data in (a, ints):
        for name, fn in fns.items():
            for axis in range(data.ndim):
                p.array(f'ND.reduce("{name}", {arr(data)}, {axis}, 0, false)')
                want.append(fn(data, axis=axis))
            p.array(f'ND.reduce("{name}", ND.flatten({arr(data)}), 0, 0, false)')
            want.append(np.asarray(fn(data)))
        for ddof in (0, 1):
            for name, fn in (("var", np.var), ("std", np.std)):
                p.array(f'ND.reduce("{name}", {arr(data)}, -1, {ddof}, false)')
                want.append(fn(data, axis=-1, ddof=ddof))
    for name, fn in (("sum", np.nansum), ("mean", np.nanmean), ("min", np.nanmin),
                     ("max", np.nanmax), ("var", np.nanvar), ("std", np.nanstd)):
        p.array(f'ND.reduce("{name}", {arr(holes)}, 1, 0, true)')
        want.append(fn(holes, axis=1))
        p.array(f'ND.reduce("{name}", {arr(holes)}, 1, 0, false)')
        want.append(getattr(np, name)(holes, axis=1))
    p.array(f"ND.cumsum({arr(a)})")
    want.append(np.cumsum(a))
    p.array(f"ND.cumsum_axis({arr(a)}, 1)")
    want.append(np.cumsum(a, axis=1))
    p.array(f"ND.cumprod({arr(ints)})")
    want.append(np.cumprod(ints))
    for got, ref in zip(p.run(), want):
        check(got, ref, rtol=1e-12, atol=1e-12, name="reduction")


def test_summation_accuracy():
    """Pairwise summation and corrected variance on ill-conditioned data."""
    p = Program()
    p.stmt('let x as NDArray be ND.full([1000000], 0.1).')
    p.value("ND.sum(x)")
    y = 1e9 + np.array([4.0, 7.0, 13.0, 16.0])
    p.array(f'ND.reduce("var", {arr(y)}, 0, 1, false)')
    got = p.run()
    assert abs(got[0] - 100000.0) < 1e-8, got[0]
    check(got[1], np.asarray(30.0), rtol=1e-12)


def test_sort_unique_take_mask_concat_histogram():
    rng = np.random.default_rng(5)
    a = np.round(rng.standard_normal((4, 5)), 1)
    a[1, 2] = np.nan
    ints = rng.integers(0, 6, 30)
    idx = np.array([3, -1, 0, 0])
    keep = rng.random((4, 5)) > 0.5
    rows = np.array([True, False, True, True])
    p, want = Program(), []

    def case(expr, ref):
        p.array(expr)
        want.append(ref)

    case(f"ND.sort({arr(a)})", np.sort(a))
    case(f"ND.sort_axis({arr(a)}, 0)", np.sort(a, axis=0))
    case(f"ND.argsort({arr(ints)})", np.argsort(ints, kind="stable"))
    case(f"ND.unique({arr(ints)})", np.unique(ints))
    case(f"ND.unique({arr(a)})", np.unique(a))
    case(f"ND.take({arr(a)}, {arr(idx)}, 1)", np.take(a, idx, axis=1))
    case(f"ND.take({arr(a)}, {arr(idx)}, 0)", np.take(a, idx, axis=0))
    case(f"ND.mask({arr(a)}, {arr(keep)})", a[keep])
    case(f"ND.mask({arr(a)}, {arr(rows)})", a[rows])
    case(f"ND.concat([{arr(a)}, {arr(a[:2])}], 0)", np.concatenate([a, a[:2]]))
    case(f"ND.concat([{arr(a)}, {arr(a[:, :2])}], -1)", np.concatenate([a, a[:, :2]], -1))
    case(f"ND.stack([{arr(a)}, {arr(a)}])", np.stack([a, a]))
    case(f"ND.where({arr(keep)}, {arr(a)}, ND.scalar(0.0))", np.where(keep, a, 0.0))
    case("ND.arange(3, 20)", np.arange(3, 20))
    case("ND.arange_step(0.0, 1.0, 0.1)", np.arange(0.0, 1.0, 0.1))
    case("ND.linspace(-2.0, 3.0, 11)", np.linspace(-2, 3, 11))
    case(f"ND.astype({arr(a[0])}, \"f32\")", a[0].astype(np.float32))
    for got, ref in zip(p.run(), want):
        check(got, ref, rtol=1e-15)


def test_errors_are_catchable():
    cases = [
        ("ND.add(ND.zeros([2]), ND.zeros([3]))", "broadcastable"),
        ("ND.array([[1], [1, 2]])", "ragged"),
        ("ND.array([1, nil])", "Num, Int or Bool"),
        ("ND.reshape(ND.zeros([4]), [3])", "reshape"),
        ('ND.slice(ND.zeros([4]), "9")', "out of bounds"),
        ('ND.slice(ND.zeros([4]), "::0")', "step cannot be zero"),
        ('ND.slice(ND.zeros([4]), "a")', "invalid slice"),
        ("ND.zeros([100000, 100000])", "too large"),
        ("ND.zeros([-1])", "negative"),
        ("ND.mul(ND.arange(1, 3), ND.int_scalar(9223372036854775807))", "overflow"),
        ("ND.mod(ND.arange(1, 3), ND.int_scalar(0))", "modulo by zero"),
        ('ND.array_as([1.0e30], "i64")', "cannot convert"),
        ("ND.min_axis(ND.zeros([0]), 0)", "zero-size"),
        ("ND.sum_axis(ND.zeros([2]), 3)", "out of bounds"),
        ("Linalg.solve(ND.zeros([2, 2]), ND.zeros([2]))", "singular"),
        ("Linalg.cholesky(ND.full([2, 2], -1.0))", "positive definite"),
        ("Linalg.inv(ND.full([2, 2], 0.0 / 0.0))", "NaN"),
        ("Linalg.matmul(ND.zeros([2, 3]), ND.zeros([2, 3]))", "shape mismatch"),
    ]
    p = Program()
    for i, (expr, _) in enumerate(cases):
        p.stmt(f"attempt let x{i} as NDArray be {expr}. print(JSON.stringify(\"no error\")). "
               f"rescue e as Error print(JSON.stringify(e.message)). end")
        p.n += 1
    for (expr, text), got in zip(cases, p.run()):
        assert text in got, f"{expr}: {got!r}"


def test_gc_stress():
    """Collect before every allocation: any unrooted native value would crash."""
    p = Program()
    p.stmt("let a as NDArray be ND.array([[2.0, 1.0], [1.0, 3.0]]).")
    p.stmt("let s as SVD be Linalg.svd(a).")
    p.stmt('let v as NDArray be ND.slice(a, "1:").')
    p.stmt("for i from 1 to 20 do set a to ND.add(a, ND.ones([2, 2])). end")
    p.array("v")
    p.array("a")
    p.array("Linalg.qr(a).r")
    p.value("ND.to_list(ND.stack([a, a]))")
    got = p.run(env={"POR_GC_STRESS": "1"})
    check(got[0], np.array([[1.0, 3.0]]))
    check(got[1], np.array([[22.0, 21.0], [21.0, 23.0]]))


@pytest.mark.parametrize("seed", [0, 1])
def test_sort_extreme_values(seed):
    rng = np.random.default_rng(seed)
    special = [0.0, -0.0, np.inf, -np.inf, np.nan, 5e-324, -5e-324, 1e308, -1e308]
    f = rng.permutation(np.concatenate([rng.normal(size=300) * 10.0 ** rng.integers(-200, 200, 300),
                                        special * 3]))
    i = rng.permutation(np.concatenate([rng.integers(-10**12, 10**12, 200),
                                        [2**52, -(2**52), 0, 0, -1]]))
    p = Program(("ND", "JSON"))
    for a in (f[~np.isinf(f) & ~np.isnan(f)], i):
        p.array(f"ND.sort({arr(a)})")
        p.array(f"ND.argsort({arr(a)})")
    p.stmt("let inf as Num be 1.0 / 0.0.")
    p.array("ND.argsort(ND.array([inf, 0.0 / 0.0, 1.0, 0.0 - inf, 0.0, -1.0 * 0.0]))")
    out = p.run()
    for k, a in enumerate((f[~np.isinf(f) & ~np.isnan(f)], i)):
        check(out[2 * k], np.sort(a, kind="stable"), name="sort")
        check(out[2 * k + 1], np.argsort(a, kind="stable"), name="argsort")
    check(out[4], np.array([3, 4, 5, 2, 0, 1]), name="special")
