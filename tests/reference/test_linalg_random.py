"""Linear algebra against NumPy/SciPy and random streams against NumPy."""
import numpy as np
import scipy.linalg

from porrun import Program, as_array, arr, check

T = 1e-9


def spd(rng, n):
    m = rng.standard_normal((n, n))
    return m @ m.T + n * np.eye(n)


def test_products_solve_inverse_determinant():
    rng = np.random.default_rng(10)
    a, b = rng.standard_normal((5, 7)), rng.standard_normal((7, 3))
    v, w = rng.standard_normal(7), rng.standard_normal(5)
    s = rng.standard_normal((6, 6))
    rhs = rng.standard_normal((6, 2))
    p, want = Program(), []

    def case(expr, ref):
        p.array(expr)
        want.append(np.asarray(ref, dtype=np.float64))

    case(f"Linalg.matmul({arr(a)}, {arr(b)})", a @ b)
    case(f"Linalg.matmul({arr(a)}, {arr(v)})", a @ v)
    case(f"Linalg.matmul({arr(w)}, {arr(a)})", w @ a)
    case(f"Linalg.matmul(ND.transpose({arr(b)}), ND.transpose({arr(a)}))", b.T @ a.T)
    case(f"ND.scalar(Linalg.dot({arr(v)}, {arr(v)}))", v @ v)
    case(f"Linalg.outer({arr(w)}, {arr(v)})", np.outer(w, v))
    case(f"Linalg.solve({arr(s)}, {arr(rhs)})", np.linalg.solve(s, rhs))
    case(f"Linalg.solve({arr(s)}, {arr(rhs[:, 0])})", np.linalg.solve(s, rhs[:, 0]))
    case(f"Linalg.inv({arr(s)})", np.linalg.inv(s))
    case(f"ND.scalar(Linalg.det({arr(s)}))", np.linalg.det(s))
    case(f"ND.scalar(Linalg.norm({arr(a)}))", np.linalg.norm(a))
    case(f"ND.scalar(Linalg.trace({arr(s)}))", np.trace(s))
    case("ND.scalar(Linalg.norm(ND.full([2], 1.0e200)))", np.sqrt(2) * 1e200)
    for got, ref in zip(p.run(), want):
        check(got, ref, rtol=T, atol=1e-12, name="linalg")


def test_factorizations():
    rng = np.random.default_rng(11)
    for shape in ((6, 4), (4, 6), (5, 5)):
        a = rng.standard_normal(shape)
        sym = spd(rng, shape[0])
        gen = rng.standard_normal((shape[0], shape[0]))
        b = rng.standard_normal(shape[0])
        p = Program()
        p.stmt(f"let A as NDArray be {arr(a)}.")
        p.stmt(f"let S as NDArray be {arr(sym)}.")
        p.stmt("let d as SVD be Linalg.svd(A).")
        p.stmt("let q as QR be Linalg.qr(A).")
        p.stmt("let e as Eigh be Linalg.eigh(S).")
        p.stmt(f"let g as Eigvals be Linalg.eigvals({arr(gen)}).")
        p.stmt(f"let l as Lstsq be Linalg.lstsq(A, {arr(b)}).")
        for expr in ("d.u", "d.s", "d.vt", "q.q", "q.r", "e.values", "e.vectors", "g.real",
                     "g.imag", "l.solution", "l.singular_values", "Linalg.cholesky(S)"):
            p.array(expr)
        p.value("l.rank")
        *res, rank = p.run()
        u, s, vt, q, r, ew, ev, er, ei, x, sv, chol = map(as_array, res)
        k = min(shape)
        np.testing.assert_allclose(s, np.linalg.svd(a, compute_uv=False), rtol=T)
        np.testing.assert_allclose(u @ np.diag(s) @ vt, a, atol=1e-12)
        np.testing.assert_allclose(u.T @ u, np.eye(k), atol=1e-12)
        np.testing.assert_allclose(q @ r, a, atol=1e-12)
        np.testing.assert_allclose(q.T @ q, np.eye(k), atol=1e-12)
        np.testing.assert_allclose(r, np.triu(r), atol=0)
        np.testing.assert_allclose(ew, np.linalg.eigvalsh(sym), rtol=T)
        np.testing.assert_allclose(sym @ ev, ev * ew, atol=1e-10)
        got = np.sort_complex(er + 1j * ei)
        np.testing.assert_allclose(got, np.sort_complex(np.linalg.eigvals(gen)), atol=1e-10)
        ref_x, _, ref_rank, ref_sv = np.linalg.lstsq(a, b, rcond=None)
        np.testing.assert_allclose(x, ref_x, rtol=1e-9)
        np.testing.assert_allclose(sv, ref_sv, rtol=T)
        assert rank == ref_rank
        np.testing.assert_allclose(chol, scipy.linalg.cholesky(sym, lower=True), rtol=T, atol=1e-14)


def test_random_matches_numpy_pcg64():
    seeds = [0, 1, 42, 2**32 - 1, 2**32, 2**62 + 12345]
    p = Program()
    for seed in seeds:
        p.array(f"Random.random(Random.seed({seed}), [64])")
    p.array("Random.uniform(Random.seed(7), -3.0, 5.0, [10, 3])")
    got = p.run()
    for seed, res in zip(seeds, got):
        check(res, np.random.default_rng(seed).random(64), name=f"seed {seed}")
    check(got[-1], np.random.default_rng(7).uniform(-3, 5, (10, 3)), rtol=1e-15)


def test_random_distributions():
    p = Program()
    p.stmt("let g as Rng be Random.seed(3).")
    p.array("Random.normal(g, 2.0, 3.0, [200000])")
    p.array("Random.exponential(g, 2.0, [200000])")
    p.array("Random.integers(g, -2, 3, [100000])")
    p.array("Random.permutation(g, 1000)")
    p.array("Random.choice(g, ND.arange(10, 20), 10, false)")
    normal, expo, ints, perm, choice = map(as_array, p.run())
    assert abs(normal.mean() - 2) < 0.03 and abs(normal.std() - 3) < 0.03
    assert abs(expo.mean() - 2) < 0.03 and expo.min() >= 0
    values, counts = np.unique(ints, return_counts=True)
    assert values.tolist() == [-2, -1, 0, 1, 2] and abs(counts - 20000).max() < 700
    assert sorted(perm.tolist()) == list(range(1000))
    assert sorted(choice.tolist()) == list(range(10, 20))
